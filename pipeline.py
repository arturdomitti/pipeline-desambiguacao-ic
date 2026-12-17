import os
import re
import json
import uuid
import time
import argparse
import traceback
import requests
import difflib
import pandas as pd
import networkx as nx
from openai import OpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()  # carrega variáveis de um arquivo .env na mesma pasta, se existir
except ImportError:
    pass  # se python-dotenv não estiver instalado, segue usando só variáveis de ambiente do sistema


# ==============================================================================
# CONFIGURAÇÕES E GERENCIAMENTO DE CHECKPOINTS (CACHE)
# ==============================================================================

CACHE_DIR = ".pipeline_cache"
MAILTO = "arturdomitti@usp.br"  # usado no "polite pool" do OpenAlex para aumentar o rate limit
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY")  # gratuito em openalex.org/settings/api; eleva o orçamento diário de $0.10 (sem key, compartilhado por IP) para $1 (por conta)

def ensure_cache_dir():
    """Garante a existência do diretório de estado/cache."""
    os.makedirs(CACHE_DIR, exist_ok=True)

def load_checkpoint(filename: str):
    """Carrega dados salvos de um passo anterior se o arquivo existir."""
    filepath = os.path.join(CACHE_DIR, filename)
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def save_checkpoint(filename: str, data):
    """Salva estado intermediário em formato JSON para persistência rápida."""
    ensure_cache_dir()
    filepath = os.path.join(CACHE_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def append_llm_result(result_row: dict, filename="llm_results_checkpoint.jsonl"):
    """Salva incrementalmente cada resposta da LLM em arquivo JSONL."""
    ensure_cache_dir()
    filepath = os.path.join(CACHE_DIR, filename)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(result_row, ensure_ascii=False) + "\n")

def load_llm_results_checkpoint(filename="llm_results_checkpoint.jsonl") -> dict:
    """Carrega os vereditos já processados para evitar reconsultar a LLM."""
    filepath = os.path.join(CACHE_DIR, filename)
    processed = {}
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    # Chave única formada por: Docente_ID_Candidato
                    key = f"{row.get('Docente_ID', row['Docente_Sucupira'])}_{row['OpenAlex_ID']}"
                    processed[key] = row
    return processed

def make_tag(ppg_filter, sample_size) -> str:
    """Sufixo de cache: muda se o filtro de PPG ou o tamanho da amostra mudar."""
    ppg_key = re.sub(r"\W+", "_", ppg_filter)[:30] if ppg_filter else "todos"
    size_key = sample_size if sample_size else "all"
    return f"{size_key}_{ppg_key}"


def normalize_inst(name: str) -> set:
    """Normaliza nome de instituição (PT/EN) em um conjunto de tokens comparáveis."""
    import unicodedata
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    trad = {"universidade": "university", "estadual": "state", "instituto": "institute",
            "faculdade": "college", "centro": "center"}
    stop = {"de", "do", "da", "dos", "das", "of", "the", "and", "e"}
    return {trad.get(t, t) for t in s.split() if t not in stop}


def same_institution(inst_sucupira: str, aff_openalex: str, threshold: float = 0.6) -> bool:
    a, b = normalize_inst(inst_sucupira), normalize_inst(aff_openalex)
    if not a or not b:
        return False
    return len(a & b) / len(a | b) >= threshold


# ==============================================================================
# FUNÇÕES DE COLETA DE DADOS (SUCUPIRA & OPENALEX)
# ==============================================================================

def calculate_name_similarity(name1: str, name2: str) -> float:
    matcher = difflib.SequenceMatcher(None, name1.lower(), name2.lower())
    return float(matcher.ratio())


class FalhaAPI(Exception):
    pass


# --- controle de gasto no OpenAlex (lido dos cabecalhos de cada resposta) ---
GASTO_USD = 0.0        # custo acumulado nesta execucao
SALDO_PREPAGO = None   # saldo pre-pago informado pela API (US$)
MAX_USD = None         # teto de gasto desta execucao (--max-usd)
RESERVA_USD = 0.05     # para quando o saldo pre-pago chegar neste valor
CACHE_AUTORES = {}     # evita repetir buscas/obras iguais na mesma execucao
CACHE_OBRAS = {}
LOG_CHAMADAS = True    # registra cada chamada ao OpenAlex em .pipeline_cache/openalex_calls.jsonl
LOG_RAW = False        # (--log-raw) guarda tambem a resposta completa, comprimida


def log_chamada(url, params, response, tentativa):
    """Uma linha por chamada: endpoint, parametros (sem chave/e-mail), status, custo e meta."""
    if not LOG_CHAMADAS:
        return
    try:
        ensure_cache_dir()
        h = response.headers
        reg = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "endpoint": url.rstrip("/").rsplit("/", 1)[-1],
            "params": {k: v for k, v in params.items() if k not in ("api_key", "mailto")},
            "status": response.status_code,
            "tentativa": tentativa,
            "cost_usd": h.get("x-ratelimit-cost-usd"),
            "credits_used": h.get("x-ratelimit-credits-used"),
            "limit_usd": h.get("x-ratelimit-limit-usd"),
            "remaining_usd": h.get("x-ratelimit-remaining-usd"),
            "prepaid_remaining_usd": h.get("x-ratelimit-prepaid-remaining-usd"),
        }
        try:
            corpo = response.json()
        except ValueError:
            corpo = None
        if isinstance(corpo, dict):
            reg["meta"] = corpo.get("meta")
            reg["n_resultados"] = len(corpo.get("results") or [])
        with open(os.path.join(CACHE_DIR, "openalex_calls.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(reg, ensure_ascii=False) + "\n")
        if LOG_RAW:
            import gzip
            with gzip.open(os.path.join(CACHE_DIR, "openalex_raw.jsonl.gz"), "at", encoding="utf-8") as f:
                f.write(json.dumps({"ts": reg["ts"], "endpoint": reg["endpoint"],
                                    "params": reg["params"], "raw": corpo}, ensure_ascii=False) + "\n")
    except Exception:
        pass  # o log nunca pode derrubar a pipeline


def registrar_custo(response):
    global GASTO_USD, SALDO_PREPAGO
    try:
        GASTO_USD += float(response.headers.get("x-ratelimit-cost-usd", 0) or 0)
        saldo = response.headers.get("x-ratelimit-prepaid-remaining-usd")
        if saldo is not None:
            SALDO_PREPAGO = float(saldo)
    except (TypeError, ValueError):
        pass


def checar_orcamento():
    if MAX_USD is not None and GASTO_USD >= MAX_USD:
        raise SystemExit(f"Teto de US$ {MAX_USD:.2f} atingido (gasto US$ {GASTO_USD:.3f}). "
                         "Rode de novo para continuar de onde parou.")
    if SALDO_PREPAGO is not None and SALDO_PREPAGO <= RESERVA_USD:
        raise SystemExit(f"Saldo pre-pago em US$ {SALDO_PREPAGO:.3f} (reserva US$ {RESERVA_USD:.2f}). Parando.")


def fetch_with_retry(url, params, headers, max_retries=5, timeout=15):
    """
    Faz requests.get com retry e backoff exponencial em caso de 429 (rate limit)
    ou erro de rede. Retorna o objeto Response em caso de sucesso, ou None se
    todas as tentativas falharem.
    """
    for attempt in range(max_retries):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=timeout)
            log_chamada(url, params, response, attempt)
            if response.status_code == 429:
                wait = 2 ** attempt  # 1, 2, 4, 8, 16s
                time.sleep(wait)
                continue
            registrar_custo(response)
            return response
        except requests.exceptions.RequestException:
            wait = 2 ** attempt
            time.sleep(wait)
    return None


def fetch_author_works_from_openalex(author_id: str, max_works: int = 10, max_year: int = 2024) -> list:
    clean_id = author_id.split("/")[-1] if "/" in str(author_id) else author_id
    chave = (clean_id, max_works, max_year)
    if chave in CACHE_OBRAS:
        return CACHE_OBRAS[chave]
    url = "https://api.openalex.org/works"

    params = {
        "filter": f"author.id:{clean_id},from_publication_date:1900-01-01,to_publication_date:{max_year}-12-31",
        "per_page": max_works,
        "sort": "publication_date:desc",
        "mailto": MAILTO,
    }
    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY
    headers = {"User-Agent": f"IC-WebSensors ({MAILTO})"}

    response = fetch_with_retry(url, params, headers)
    if response is None or response.status_code != 200:
        raise FalhaAPI(getattr(response, "status_code", "sem resposta (429 ou rede)"))

    try:
        results = response.json().get("results", [])
        works_data = []
        for work in results:
            coauthors = [
                m.get("author", {}).get("display_name", "")
                for m in work.get("authorships", [])
            ]
            works_data.append({
                "title": work.get("title", "Sem título"),
                "year": work.get("publication_year", None),
                "coauthors": coauthors
            })
        CACHE_OBRAS[chave] = works_data
        return works_data
    except Exception:
        return []


def fetch_openalex_candidates(target_name: str, tau_lex: float = 0.65, top_n: int = 5, max_year: int = 2024) -> list:
    chave = (target_name, tau_lex, top_n, max_year)
    if chave in CACHE_AUTORES:
        return CACHE_AUTORES[chave]
    url = "https://api.openalex.org/authors"
    params = {"search": target_name, "per_page": top_n, "mailto": MAILTO}
    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY
    headers = {"User-Agent": f"IC-WebSensors ({MAILTO})"}
    candidates = []

    response = fetch_with_retry(url, params, headers)
    if response is None or response.status_code != 200:
        raise FalhaAPI(getattr(response, "status_code", "sem resposta (429 ou rede)"))

    try:
        data = response.json()
        raw_results = data.get("results", []) if isinstance(data, dict) else []

        for auth in raw_results:
            if not isinstance(auth, dict):
                continue

            display_name = auth.get("display_name") or ""
            if not display_name:
                continue

            sim = calculate_name_similarity(target_name, display_name)
            if sim < tau_lex:
                continue

            raw_id = auth.get("id") or ""
            auth_id = raw_id.split("/")[-1] if raw_id else ""

            raw_insts = auth.get("last_known_institutions") or []
            affiliations = [inst.get("display_name") for inst in raw_insts if isinstance(inst, dict) and inst.get("display_name")]

            works = fetch_author_works_from_openalex(auth_id, max_works=10, max_year=max_year) if auth_id else []

            candidates.append({
                "id": auth_id,
                "name": display_name,
                "source": "OpenAlex",
                "validated": False,
                "lexical_similarity": sim,
                "works": works,
                "affiliations": affiliations
            })

        CACHE_AUTORES[chave] = candidates
        return candidates
    except FalhaAPI:
        raise
    except Exception as e:
        raise FalhaAPI(e)


# ==============================================================================
# PIPELINE BASEADA EM STEPS (ETAPAS)
# ==============================================================================

def step_1_load_sucupira(autores_csv, producoes_csv, ppg_filter=None, sample_size=0, max_year=2024) -> list:
    """STEP 1: Carrega dados validados da Sucupira (só docentes) e monta o dataset.
    ppg_filter=None -> base inteira. sample_size=0 -> todos os docentes."""
    ppg_key = re.sub(r"\W+", "_", ppg_filter)[:30] if ppg_filter else "todos"
    size_key = sample_size if sample_size else "all"
    cache_key = f"step1_docentes_{size_key}_{ppg_key}.json"

    cached_data = load_checkpoint(cache_key)
    if cached_data:
        print("--> [STEP 1] Carregado do Cache (Sucupira).")
        return cached_data

    print("\n[STEP 1] Lendo arquivos CSV da Sucupira...")
    if isinstance(autores_csv, str):
        autores_csv = [autores_csv]
    df_autores = pd.concat(
        [pd.read_csv(p, sep=";", encoding="iso-8859-1", low_memory=False, on_bad_lines="skip")
         for p in autores_csv],
        ignore_index=True,
    )
    df_autores = df_autores.drop_duplicates()

    # só docentes
    df_autores = df_autores[df_autores["ID_PESSOA_DOCENTE"].notna()].copy()
    df_autores["ID_PESSOA_DOCENTE"] = (
        df_autores["ID_PESSOA_DOCENTE"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    )

    # filtro de PPG opcional
    if ppg_filter:
        df_autores = df_autores[
            (df_autores["CD_PROGRAMA_IES"].astype(str) == ppg_filter) |
            (df_autores["NM_PROGRAMA_IES"].str.contains(ppg_filter, case=False, na=False))
        ]

    if isinstance(producoes_csv, str):
        producoes_csv = [producoes_csv]
    dfs_prod = []
    for p in producoes_csv:
        df_tmp = pd.read_csv(p, sep=";", encoding="iso-8859-1", low_memory=False, on_bad_lines="skip")
        nome_arq = os.path.basename(p).lower()
        if "artpe" in nome_arq:
            df_tmp["_PRIORIDADE"] = 1
        elif "anais" in nome_arq:
            df_tmp["_PRIORIDADE"] = 2
        elif "livro" in nome_arq:
            df_tmp["_PRIORIDADE"] = 3
        else:
            df_tmp["_PRIORIDADE"] = 4
        dfs_prod.append(df_tmp)
    df_producoes = pd.concat(dfs_prod, ignore_index=True)

    col_key_autores = "ID_ADD_PRODUCAO_INTELECTUAL" if "ID_ADD_PRODUCAO_INTELECTUAL" in df_autores.columns else "ID_PRODUCAO_INTELECTUAL"
    col_key_producoes = "ID_ADD_PRODUCAO_INTELECTUAL" if "ID_ADD_PRODUCAO_INTELECTUAL" in df_producoes.columns else "ID_PRODUCAO_INTELECTUAL"

    colunas_possiveis_titulo = ["NM_PRODUCAO", "DS_TITULO", "NM_TITULO", "NM_PRODUCAO_INTELECTUAL"]
    coluna_titulo = next((c for c in colunas_possiveis_titulo if c in df_producoes.columns), df_producoes.columns[0])

    colunas_possiveis_ano = ["AN_BASE_REVISION", "AN_BASE", "NU_ANO_PRODUCAO", "AN_PRODUCAO"]
    coluna_ano = next((c for c in colunas_possiveis_ano if c in df_producoes.columns), None)

    if coluna_ano:
        print(df_producoes[coluna_ano].value_counts().sort_index())
    else:
        print("Aviso: nenhuma coluna de ano encontrada em df_producoes")

    # limpa as chaves do merge (sem "nan" casando entre si)
    df_autores = df_autores.dropna(subset=[col_key_autores]).copy()
    df_producoes = df_producoes.dropna(subset=[col_key_producoes]).copy()
    df_autores[col_key_autores] = df_autores[col_key_autores].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df_producoes[col_key_producoes] = df_producoes[col_key_producoes].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

    # renomeia título e ano pra nomes fixos: evita colisão de colunas no merge
    # (AN_BASE existe nos dois arquivos e viraria AN_BASE_x / AN_BASE_y)
    df_prod_subset = pd.DataFrame({
        col_key_producoes: df_producoes[col_key_producoes],
        "TITULO_PROD": df_producoes[coluna_titulo],
        "ANO_PROD": pd.to_numeric(df_producoes[coluna_ano], errors="coerce").fillna(0).astype(int) if coluna_ano else 0,
        "_PRIORIDADE": df_producoes["_PRIORIDADE"],
    }).sort_values("_PRIORIDADE").drop_duplicates(subset=[col_key_producoes, "TITULO_PROD"])

    df_merged = pd.merge(df_autores, df_prod_subset, left_on=col_key_autores, right_on=col_key_producoes, how="left")

    coluna_autor = "NM_AUTOR" if "NM_AUTOR" in df_merged.columns else "NM_DOCENTE"

    # amostra de docentes (por ID, não por nome)
    docentes_df = df_merged.drop_duplicates(subset=["ID_PESSOA_DOCENTE"])[
        ["ID_PESSOA_DOCENTE", coluna_autor, "NM_PROGRAMA_IES", "NM_ENTIDADE_ENSINO"]
    ]
    if sample_size:
        docentes_df = docentes_df.head(sample_size)

    # 10 obras mais recentes por docente (priorizando artpe > anais > livro)
    df_top = (
        df_merged[df_merged["ID_PESSOA_DOCENTE"].isin(docentes_df["ID_PESSOA_DOCENTE"])]
        .query("ANO_PROD <= @max_year")
        .sort_values(["_PRIORIDADE", "ANO_PROD"], ascending=[True, False])
        .drop_duplicates(subset=["ID_PESSOA_DOCENTE", "TITULO_PROD"])
        .groupby("ID_PESSOA_DOCENTE", sort=False)
        .head(10)
    )
    obras_por_docente = {
        doc_id: g for doc_id, g in df_top.groupby("ID_PESSOA_DOCENTE", sort=False)
    }

    dataset = []
    for _, d in docentes_df.iterrows():
        g = obras_por_docente.get(d["ID_PESSOA_DOCENTE"])
        works = []
        if g is not None:
            for _, r in g.iterrows():
                works.append({
                    "title": str(r["TITULO_PROD"]),
                    "year": int(r["ANO_PROD"]) if r["ANO_PROD"] != 0 else "N/A",
                })
        dataset.append({
            "docente_id": str(d["ID_PESSOA_DOCENTE"]),
            "docente_name": d[coluna_autor],
            "programa": d["NM_PROGRAMA_IES"],
            "instituicao": d["NM_ENTIDADE_ENSINO"],
            "validated_works": works,
        })

    save_checkpoint(cache_key, dataset)
    print(f"--> [STEP 1] Concluído e salvo: {len(dataset)} docentes na amostra.")
    return dataset


def step_2_fetch_candidates(dataset_docentes, tag: str) -> list:
    """STEP 2: Consulta o OpenAlex, salvando incrementalmente (base grande demora horas)."""
    cache_key = f"step2_openalex_candidates_{tag}.json"
    cached_data = load_checkpoint(cache_key)
    if cached_data:
        print(f"--> [STEP 2] Carregado do Cache ({len(cached_data)} docentes).")
        return cached_data

    partial_file = f"step2_partial_{tag}.jsonl"
    partial_path = os.path.join(CACHE_DIR, partial_file)
    done = {}
    if os.path.exists(partial_path):
        with open(partial_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    done[row["docente_id"]] = row
        print(f"--> [STEP 2] Retomando: {len(done)} docentes já buscados.")

    print("\n[STEP 2] Consultando candidatos no OpenAlex...")
    enriched_dataset = []
    total = len(dataset_docentes)
    falhas = seguidas = buscados = 0

    for idx, item in enumerate(dataset_docentes, start=1):
        doc_id = item["docente_id"]
        if doc_id in done:
            enriched_dataset.append(done[doc_id])
            continue

        checar_orcamento()
        print(f"  [{idx}/{total}] Buscando para: {item['docente_name']}")
        try:
            cands = fetch_openalex_candidates(item["docente_name"], tau_lex=0.65, top_n=5, max_year=2024)
        except FalhaAPI as e:
            # nao salva nada: este docente sera buscado de novo na proxima execucao
            falhas += 1
            seguidas += 1
            print(f"    -> Falha na API: {e}")
            if seguidas >= 5:
                raise SystemExit("5 falhas seguidas.")
            continue
        seguidas = 0
        row = {**item, "candidates": cands}
        append_llm_result(row, partial_file)  # só anexa uma linha JSON no arquivo
        enriched_dataset.append(row)
        buscados += 1
        if buscados % 25 == 0:
            print(f"    $$ {buscados} docentes buscados | gasto US$ {GASTO_USD:.3f} "
                  f"({GASTO_USD / buscados:.5f} por docente) | saldo pre-pago: {SALDO_PREPAGO}")

    if buscados:
        print(f"--> [STEP 2] Gasto nesta execucao: US$ {GASTO_USD:.3f} em {buscados} docentes "
              f"(saldo pre-pago: {SALDO_PREPAGO})")
    if falhas:
        raise SystemExit(f"{falhas} docentes falharam. Rode de novo para buscar so esses.")
    save_checkpoint(cache_key, enriched_dataset)
    print("--> [STEP 2] Concluído e salvo.")
    return enriched_dataset


def step_3_build_graph_contexts(enriched_dataset, tag: str) -> list:
    """STEP 3: Constrói os grafos usando programa/instituição reais de cada docente."""
    cache_key = f"step3_graph_contexts_{tag}.json"
    cached_data = load_checkpoint(cache_key)
    if cached_data:
        print(f"--> [STEP 3] Carregado do Cache ({len(cached_data)} pares).")
        return cached_data

    print("\n[STEP 3] Gerando Grafos e Extraindo Evidências Estruturais...")
    eval_pairs = []

    for item in enriched_dataset:
        doc_id = item["docente_id"]
        doc_name = item["docente_name"]
        programa = str(item.get("programa") or "Programa não informado")
        instituicao = str(item.get("instituicao") or "Instituição não informada")
        val_works = item["validated_works"]

        for c in item["candidates"]:
            G = nx.MultiDiGraph()
            G.add_node("A1", node_type="author", label=doc_name, source="Sucupira", validated=True)
            G.add_node("P1", node_type="graduate_program", label=programa, source="Sucupira", validated=True)
            G.add_node("I1", node_type="institution", label=instituicao, source="Sucupira", validated=True)
            G.add_edge("A1", "P1", relation="member_of_ppg", source="Sucupira", validated=True)
            G.add_edge("P1", "I1", relation="hosted_by", source="Sucupira", validated=True)

            for i, w in enumerate(val_works, start=1):
                w_id = f"W1_{i}"
                G.add_node(w_id, node_type="work", label=w["title"], source="Sucupira", validated=True, year=w["year"])
                G.add_edge("A1", w_id, relation="author_of", source="Sucupira", validated=True)

            cand_id = "A2"
            G.add_node(cand_id, node_type="author", label=c["name"], source="OpenAlex", validated=False)

            for aff in c.get("affiliations", []):
                if same_institution(instituicao, aff):
                    # só liga ao I1 quando a instituição realmente bate com a do docente
                    G.add_edge(cand_id, "I1", relation="affiliated_with", source="OpenAlex", validated=False)
                else:
                    inst_id = f"I_{uuid.uuid4().hex[:8]}"
                    G.add_node(inst_id, node_type="institution", label=aff, source="OpenAlex", validated=False)
                    G.add_edge(cand_id, inst_id, relation="affiliated_with", source="OpenAlex", validated=False)

            cand_works = []
            for i, w in enumerate(c.get("works", []), start=1):
                w_id = f"W2_{i}"
                G.add_node(w_id, node_type="work", label=w["title"], source="OpenAlex", validated=False, year=w["year"])
                G.add_edge(cand_id, w_id, relation="author_of", source="OpenAlex", validated=False)
                cand_works.append({"title": w["title"], "year": w["year"]})

            UG = nx.Graph(G)
            paths = list(nx.all_simple_paths(UG, source="A1", target=cand_id, cutoff=5))

            path_evidences = []
            for p in paths:
                parts = []
                for n_id in p:
                    nd = G.nodes[n_id]
                    parts.append(f"{n_id} [{nd['node_type']}] \"{nd['label']}\"")
                path_evidences.append(" | ".join(parts))

            context = {
                "validated_author": {
                    "name": doc_name, "source": "Sucupira",
                    "program": programa, "institution": instituicao,
                    "works": val_works,
                },
                "candidate_author": {
                    "name": c["name"], "source": "OpenAlex",
                    "affiliations": c.get("affiliations", []),
                    "works": cand_works,
                },
                "graph_paths": path_evidences,
            }

            eval_pairs.append({
                "docente_id": doc_id,
                "docente_name": doc_name,
                "programa": programa,
                "instituicao": instituicao,
                "candidate": c,
                "validated_works": val_works,
                "candidate_works": cand_works,
                "context": context,
            })

    save_checkpoint(cache_key, eval_pairs)
    print(f"--> [STEP 3] Concluído e salvo: {len(eval_pairs)} pares para avaliação.")
    return eval_pairs


def step_4_process_llm_with_resilience(eval_pairs, client, model_name) -> list:
    """STEP 4: Chama a LLM com salvamento incremental para suportar falhas/reboots."""
    print("\n[STEP 4] Enviando requisições para a LLM com Resiliência/Checkpoint...")

    already_processed = load_llm_results_checkpoint()
    results = list(already_processed.values())

    SYSTEM_PROMPT = """
    Você realiza resolução de entidades em grafos de conhecimento.
    Retorne exclusivamente um objeto JSON válido contendo:
    same_person, confidence, validated_author_topics, candidate_author_topics, topic_evidence, structural_evidence, contrary_evidence, reasoning_summary, decision
    decision deve assumir um dos valores: validate_candidate, reject_candidate, uncertain
    """.strip()

    sem_credito = 0
    for idx, pair in enumerate(eval_pairs, start=1):
        doc_id = pair["docente_id"]
        doc_name = pair["docente_name"]
        cand = pair["candidate"]
        cand_id = cand["id"]
        pair_key = f"{doc_id}_{cand_id}"

        if pair_key in already_processed:
            print(f"  [{idx}/{len(eval_pairs)}] Pulo (Já processado no Checkpoint): {doc_name} <-> {cand['name']}")
            continue

        print(f"  [{idx}/{len(eval_pairs)}] Consultando LLM: {doc_name} <-> {cand['name']} (ID: {cand_id})...")

        USER_PROMPT = f"Analise o seguinte par de pesquisadores:\n\nCONTEXTO:\n{json.dumps(pair['context'], ensure_ascii=False, indent=2)}".strip()

        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_PROMPT}
                ],
                temperature=0
            )
            content = response.choices[0].message.content
            cleaned_content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.MULTILINE)
            res = json.loads(cleaned_content)

            trabalhos_sucupira_str = "\n".join([f"{w['title']} ({w['year']})" for w in pair["validated_works"]])
            trabalhos_openalex_str = "\n".join([f"{w['title']} ({w['year']})" for w in pair["candidate_works"]])

            row = {
                "Docente_ID": doc_id,
                "Docente_Sucupira": doc_name,
                "Programa": pair["programa"],
                "Instituicao": pair["instituicao"],
                "Candidato_OpenAlex": cand["name"],
                "OpenAlex_ID": cand_id,
                "Similaridade_Lexical": round(cand["lexical_similarity"], 2),
                "Decisao_Modelo": res.get("decision"),
                "Mesma_Pessoa": res.get("same_person"),
                "Confianca_LLM": res.get("confidence"),
                "Topicos_Sucupira": ", ".join(res.get("validated_author_topics", [])),
                "Topicos_OpenAlex": ", ".join(res.get("candidate_author_topics", [])),
                "Obras_Sucupira": trabalhos_sucupira_str,
                "Obras_OpenAlex": trabalhos_openalex_str,
                "Evidencia_Estrutural": res.get("structural_evidence"),
                "Evidencia_Tematica": res.get("topic_evidence"),
                "Evidencia_Contraria": res.get("contrary_evidence"),
                "Resumo_Raciocinio": res.get("reasoning_summary")
            }

            # Salva IMEDIATAMENTE no arquivo de checkpoint incremental
            append_llm_result(row)
            results.append(row)
            print("    -> Sucesso e salvo no Checkpoint!")
            sem_credito = 0

        except Exception as e:
            print(f"    -> Erro na requisição LLM: {str(e)[:300]}. O progresso anterior permanece seguro.")
            if "402" in str(e):
                sem_credito += 1
                if sem_credito >= 3:
                    print("!!! LLM INTERROMPIDA: sem creditos (402 tres vezes seguidas). "
                          "Recarregue e rode de novo para continuar de onde parou.")
                    break
            else:
                sem_credito = 0

    print(f"--> [STEP 4] Concluído. Total de avaliações finalizadas: {len(results)}")
    return results


def step_5_export_reports(results, output_path):
    """STEP 5: Exporta os resultados finais consolidando a execução."""
    print("\n[STEP 5] Exportando relatórios finais...")
    if not results:
        print("Aviso: Nenhum resultado para exportar.")
        return

    df_out = pd.DataFrame(results)
    csv_output = output_path.replace(".xlsx", ".csv")

    try:
        df_out.to_excel(output_path, index=False)
        print(f" Planilha Excel gerada: {output_path}")
    except Exception as e:
        print(f"Aviso ao salvar Excel (necessário openpyxl): {e}")

    df_out.to_csv(csv_output, index=False, sep=";", encoding="utf-8-sig")
    print(f" Arquivo CSV gerado: {csv_output}")


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    global MAX_USD, RESERVA_USD, LOG_RAW
    parser = argparse.ArgumentParser(description="Pipeline de desambiguação")
    parser.add_argument("--autores", nargs="+", default=[
    "br-capes-colsucup-prod-autor-2021a2024-2025-12-01-bibliografica-artpe-2021.csv",
    "br-capes-colsucup-prod-autor-2021a2024-2025-12-01-bibliografica-artpe-2022.csv",
    "br-capes-colsucup-prod-autor-2021a2024-2025-12-01-bibliografica-artpe-2023.csv",
    "br-capes-colsucup-prod-autor-2021a2024-2025-12-01-bibliografica-artpe-2024.csv",
    "br-capes-colsucup-prod-autor-2021a2024-2025-12-01-bibliografica-anais-2021.csv",
    "br-capes-colsucup-prod-autor-2021a2024-2025-12-01-bibliografica-anais-2022.csv",
    "br-capes-colsucup-prod-autor-2021a2024-2025-12-01-bibliografica-anais-2023.csv",
    "br-capes-colsucup-prod-autor-2021a2024-2025-12-01-bibliografica-anais-2024.csv",
    "br-capes-colsucup-prod-autor-2021a2024-2025-12-01-bibliografica-livro.csv"
    ])
    parser.add_argument("--producoes", nargs="+", default=[
        "br-capes-colsucup-producao-2021a2024-2025-12-01-bibliografica-artpe-p1.csv",
        "br-capes-colsucup-producao-2021a2024-2025-12-01-bibliografica-artpe-p2.csv",
        "br-capes-colsucup-producao-2021a2024-2025-12-01-bibliografica-anais.csv",
        "br-capes-colsucup-producao-2021a2024-2025-12-01-bibliografica-livro.csv",
    ])
    parser.add_argument("--ppg", default=None, help="Filtro de programa (vazio = base inteira)")
    parser.add_argument("--sample-size", type=int, default=0, help="0 = todos os docentes")
    parser.add_argument("--model", default="cortex-icmc")
    parser.add_argument("--output", default="teste_desambiguacao.xlsx")
    parser.add_argument("--reset-cache", action="store_true", help="Apaga todos os checkpoints locais antes de iniciar")
    parser.add_argument("--max-usd", type=float, default=None,
                        help="Teto de gasto no OpenAlex nesta execucao (US$); para ao atingir")
    parser.add_argument("--reserva-usd", type=float, default=0.05,
                        help="Para quando o saldo pre-pago do OpenAlex chegar a este valor (US$)")
    parser.add_argument("--log-raw", action="store_true",
                        help="Guarda tambem a resposta completa do OpenAlex (comprimida; ocupa espaco)")

    args = parser.parse_args()
    MAX_USD, RESERVA_USD, LOG_RAW = args.max_usd, args.reserva_usd, args.log_raw

    if args.reset_cache:
        import shutil
        if os.path.exists(CACHE_DIR):
            shutil.rmtree(CACHE_DIR)
            print("Cache resetado!")

    api_key = os.getenv("AGENTS4GOV_API_KEY")
    if not api_key:
        api_key = input("Insira a sua API Key do Agents4Gov: ").strip()

    client = OpenAI(api_key=api_key, base_url="https://agents4gov.icmc.usp.br/api/v1")

    # Execução encadeada dos Steps com tolerância a falhas
    tag = make_tag(args.ppg, args.sample_size)

    dataset = step_1_load_sucupira(args.autores, args.producoes, args.ppg, args.sample_size)
    enriched_dataset = step_2_fetch_candidates(dataset, tag)
    eval_pairs = step_3_build_graph_contexts(enriched_dataset, tag)
    llm_results = step_4_process_llm_with_resilience(eval_pairs, client, args.model)
    step_5_export_reports(llm_results, args.output)

    print("\n" + "="*70)
    print("PIPELINE EXECUTADA COM SUCESSO!")
    print("="*70)

if __name__ == "__main__":
    main()