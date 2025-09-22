import io, zipfile, tempfile, os, math, traceback
import pandas as pd
import streamlit as st

from investor_personalizer_cli.io import (
    read_targets_minimal, write_enriched_tsv, write_excel
)
from investor_personalizer_cli.enrich import enrich_batch
from investor_personalizer_cli.copywriting import write_copy
from investor_personalizer_cli.qc import enforce_dedup
from investor_personalizer_cli.config import Settings
from openai import OpenAI

def df_to_xlsx_bytes(df: pd.DataFrame, sheet_name="Sheet1") -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
        df.to_excel(w, sheet_name=sheet_name, index=False)
    buf.seek(0)
    return buf.getvalue()

def sanitize_df(df):
    """Normalize DataFrame columns that might contain lists/dicts to strings"""
    cols_maybe_list = [
        "strategy_tags", "sources_cited", "source_notes",
        "recent_deal_one_liner", "why_fit_oneliner", "check_size_notes"
    ]
    for c in cols_maybe_list:
        if c in df.columns:
            df[c] = df[c].apply(lambda v: "; ".join(v) if isinstance(v, list) else ("" if v is None else str(v)))
    return df

def copy_status_frame(copy_df):
    req = ["target_id","opening_paragraph","subject_A","subject_B"]
    def ok(r): return all(str(r.get(c,"")).strip() for c in req)
    s = copy_df.apply(ok, axis=1)
    copy_df["copy_status"] = s.map({True:"ok", False:"missing"})
    return copy_df

def ensure_copy_metadata(copy_df, df_en):
    """Attach firm/person/email to copy_df by target_id; fill missing cols for safe display."""
    meta_cols = ["target_id", "firm_name", "person_name", "email"]
    meta = df_en[[c for c in meta_cols if c in df_en.columns]].drop_duplicates("target_id")
    out = copy_df.merge(meta, on="target_id", how="left")
    # ensure columns exist for display even if merge failed to find them
    for c in ["firm_name", "person_name", "email"]:
        if c not in out.columns:
            out[c] = ""
    return out

def safe_show(df, cols):
    have = [c for c in cols if c in df.columns]
    return df[have]

def _freeze_copy_input(df_en):
    # only the fields the copy step needs; coerce to strings to avoid NaN/list issues
    cols = ["target_id","firm_name","person_name","strategy_tags",
            "recent_deal_one_liner","recent_deal_link","why_fit_oneliner","sources_cited"]
    missing = [c for c in cols if c not in df_en.columns]
    if missing:
        st.error(f"Enriched missing required columns: {missing}")
        st.stop()

    df = df_en[cols].copy().fillna("")
    for c in cols:
        df[c] = df[c].astype(str)

    # basic sanity: target_id unique, links present
    issues = []
    if df["target_id"].duplicated().any():
        dups = df[df["target_id"].duplicated()]["target_id"].tolist()
        issues.append(f"duplicate target_id: {dups}")
    if (df["recent_deal_link"].str.strip()=="").any():
        issues.append("some rows missing recent_deal_link")

    # dump payload for forensic checks
    import json, uuid, os, pathlib
    payload = df.to_dict(orient="records")
    pathlib.Path("/app/build/debug").mkdir(parents=True, exist_ok=True)
    fname = f"/app/build/debug/copy_input_{uuid.uuid4().hex}.json"
    with open(fname,"w",encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, indent=2))

    return df, issues, fname

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Investor Personalizer", layout="centered")

# LLM status banner
_settings = Settings()
_llm_ok = False
_llm_model = _settings.openai_model
try:
    if _settings.openai_api_key:
        _client = OpenAI(api_key=_settings.openai_api_key)
        # cheap ping
        _llm_ok = True
except Exception:
    _llm_ok = False

st.title("Investor Personalizer")
if not _settings.openai_api_key:
    st.error("LLM: No OPENAI_API_KEY found in .env (copywriting will be generic).")
elif not _llm_ok:
    st.warning(f"LLM: Key set, but model '{_llm_model}' not reachable right now.")
else:
    st.success(f"LLM: Connected (model: {_llm_model})")


# -------------------------
# Helpers (robustness)
# -------------------------
def to_str_or_empty(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and (math.isnan(x) or x in (float("inf"), float("-inf"))):
        return ""
    s = str(x).strip()
    if s.lower() in ("nan", "none", "null"):
        return ""
    return s


def _validate_batch(targets: pd.DataFrame, batch_id: str, batch_size: int) -> tuple[bool, int, bool]:
    sub = targets[targets["batch_id"] == batch_id]
    found = len(sub)
    ok = found > 0
    perfect = (found == batch_size)
    return ok, found, perfect


# -------------------------
# Run ALL batches (series)
# -------------------------
def run_all_batches(deal_df: pd.DataFrame, targets_df: pd.DataFrame, batch_size: int, settings: Settings, tmpdir: str):
    buf = io.BytesIO()
    skipped = []
    batches = sorted([to_str_or_empty(b) for b in targets_df["batch_id"].dropna().unique() if to_str_or_empty(b)])
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for b in batches:
            sub = targets_df[targets_df["batch_id"] == b]
            if len(sub) == 0:
                continue  # truly empty; skip silently
            if len(sub) != batch_size:
                skipped.append((b, len(sub)))  # warning-only, still process
            # Enrich
            df = enrich_batch(deal_df, targets_df, b, settings)
            xlsx1 = os.path.join(tmpdir, f"{b}_Enriched.xlsx")
            tsv1  = os.path.join(tmpdir, f"{b}_Enriched.tsv")
            write_enriched_tsv(df, tsv1)
            write_excel(df, xlsx1, sheet_name=b)
            # Copy
            copy_df = write_copy(deal_df, df, settings)
            copy_df = enforce_dedup(copy_df, "opening_paragraph")
            out = copy_df.merge(
                df[["batch_id","target_id","firm_name","person_name","email"]],
                on="target_id",
                how="left"
            )
            xlsx2 = os.path.join(tmpdir, f"{b}_Output.xlsx")
            tsv2  = os.path.join(tmpdir, f"{b}_Output.tsv")
            write_enriched_tsv(out, tsv2)
            write_excel(out, xlsx2, sheet_name=b)
            # Add to zip
            z.write(xlsx1, arcname=os.path.basename(xlsx1))
            z.write(tsv1,  arcname=os.path.basename(tsv1))
            z.write(xlsx2, arcname=os.path.basename(xlsx2))
            z.write(tsv2,  arcname=os.path.basename(tsv2))
    return buf.getvalue(), skipped

def run_all_batches_consolidated(deal_df, targets_df, batch_size, settings, tmpdir):
    import os, io, zipfile, pandas as pd
    from investor_personalizer_cli.enrich import enrich_batch
    from investor_personalizer_cli.copywriting import write_copy
    from investor_personalizer_cli.qc import enforce_dedup
    from investor_personalizer_cli.io import write_excel, write_enriched_tsv, to_outlook_csv

    batches = sorted([to_str_or_empty(b) for b in targets_df["batch_id"].dropna().unique() if to_str_or_empty(b)])

    enriched_all = []
    copy_all = []
    skipped = []

    for b in batches:
        sub = targets_df[targets_df["batch_id"] == b]
        if len(sub) == 0:
            continue  # truly empty; skip silently
        if len(sub) != batch_size:
            skipped.append((b, len(sub)))  # warning-only, still process
        # Enrich
        df_en = enrich_batch(deal_df, targets_df, b, settings)
        enriched_all.append(df_en)

        # Copy
        # Show diagnostics for first batch only to avoid spam
        if b == batches[0]:
            with st.expander("Copy — input payload (first batch, first 1–2 targets)"):
                preview_cols = ["target_id","firm_name","person_name","strategy_tags","recent_deal_one_liner","recent_deal_link","why_fit_oneliner","sources_cited"]
                df_preview = df_en[preview_cols].head(2).copy()
                df_preview = sanitize_df(df_preview)
                st.dataframe(df_preview, use_container_width=True)
            
            with st.expander("Deal context used for copy"):
                from investor_personalizer_cli.copywriting import _deal_fields
                st.json(_deal_fields(deal_df))
        
        df_cp = write_copy(deal_df, df_en, settings)
        df_cp = enforce_dedup(df_cp, "opening_paragraph")
        
        # Use copy_full logic for consolidated path too
        meta = df_en[["batch_id","target_id","firm_name","person_name","email"]].drop_duplicates("target_id")
        copy_full = df_cp.merge(meta, on="target_id", how="left")
        missing_from_copy = meta[~meta["target_id"].isin(df_cp["target_id"])]
        if not missing_from_copy.empty:
            blanks = missing_from_copy.assign(
                subject_A="", subject_B="", opening_paragraph="", alt_one_liner="",
                personalization_rationale="", sources_cited="", 
                self_score_relevance_1to5="", self_score_specificity_1to5="",
                self_score_tone_1to5="", risk_flags="missing_copy"
            )
            copy_full = pd.concat([copy_full, blanks], ignore_index=True)
        
        # status flag
        req = ["subject_A","subject_B","opening_paragraph"]
        copy_full["copy_status"] = copy_full.apply(
            lambda r: "ok" if all(str(r.get(k,"")).strip() for k in req)
                      else ("fallback" if str(r.get("risk_flags","")).startswith(("fallback","template_fallback")) else "missing"),
            axis=1
        )
        
        copy_all.append(copy_full)

    if not enriched_all:
        raise RuntimeError("No batches completed. Check batch sizes.")

    df_enriched = pd.concat(enriched_all, ignore_index=True)
    df_copy = pd.concat(copy_all, ignore_index=True)
    
    # Check if copy output is empty
    if df_copy.empty:
        raise RuntimeError("Copy output is empty — likely the model returned no rows or dropped target_id. Try again, or check API key/quota.")

    # Write a single workbook with two sheets
    out_xlsx = os.path.join(tmpdir, "All_Batches.xlsx")
    with pd.ExcelWriter(out_xlsx, engine="xlsxwriter") as w:
        df_enriched.to_excel(w, sheet_name="Enriched_Targets", index=False)
        df_copy.to_excel(w, sheet_name="Copy", index=False)

    # Also provide TSVs for quick paste
    out_en_tsv = os.path.join(tmpdir, "Enriched_Targets.tsv")
    out_cp_tsv = os.path.join(tmpdir, "Copy.tsv")
    write_enriched_tsv(df_enriched, out_en_tsv)
    write_enriched_tsv(df_copy, out_cp_tsv)

    # Outlook drafts CSV
    drafts_csv = to_outlook_csv(df_copy, email_col="email", subject_col="subject_A", body_col="opening_paragraph")
    out_csv = os.path.join(tmpdir, "Outlook_Drafts.csv")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        f.write(drafts_csv)

    # One ZIP with the consolidated outputs only (not per-batch clutter)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out_xlsx, arcname="All_Batches.xlsx")
        z.write(out_en_tsv, arcname="Enriched_Targets.tsv")
        z.write(out_cp_tsv, arcname="Copy.tsv")
        z.write(out_csv, arcname="Outlook_Drafts.csv")

    return buf.getvalue(), skipped, df_enriched, df_copy


# -------------------------
# Streamlit UI
# -------------------------

# ---- Sidebar controls ----
with st.sidebar:
    st.markdown("### Settings")
    st.caption("Use `.env` for keys. SITE_ONLY mode works without external APIs.")
    batch_size = st.number_input("Batch size", min_value=1, max_value=20, value=5, step=1)
    source_mode = st.selectbox("Source mode", ["SITE_ONLY", "SERPAPI", "APIFY_SERP", "APIFY_CRAWL", "INTELLIGENT"], index=0)
    consolidated = st.checkbox("Consolidate outputs", value=True)
    
    # LLM toggle with session state persistence
    if "use_llm_enrich" not in st.session_state:
        st.session_state.use_llm_enrich = False
    use_llm_enrich = st.checkbox("LLM in Enrich (if key present)", value=st.session_state.use_llm_enrich)
    st.session_state.use_llm_enrich = use_llm_enrich
    

# Create settings and apply the toggle
settings = Settings()
settings.search_mode = source_mode  # <- apply the UI choice
settings.use_llm_in_enrich = bool(use_llm_enrich)

# Status banner – now the variable exists
    has_serp = bool(settings.serpapi_key)
    has_apify = bool(settings.apify_token)
    intelligence_status = "ON" if settings.search_mode == "INTELLIGENT" else "OFF"
    st.info(f"LLM in Enrich: {'ON' if settings.use_llm_in_enrich else 'OFF'} • Source: {settings.search_mode} • Intelligence: {intelligence_status} • SerpAPI={'yes' if has_serp else 'no'} • Apify={'yes' if has_apify else 'no'}")

st.markdown("#### 1) Upload your Excel template (DealContext + Targets_Minimal)")
uploaded = st.file_uploader("Choose the Excel file (v2 template)", type=["xlsx"])
if uploaded and "workbook_bytes" not in st.session_state:
    st.session_state.workbook_bytes = uploaded.getvalue()

if "workbook_bytes" not in st.session_state:
    st.info("Upload the workbook to continue."); st.stop()

# Always load from session, not from the raw 'uploaded' object:
import io
try:
    deal, targets = read_targets_minimal(io.BytesIO(st.session_state.workbook_bytes))
except Exception as e:
    st.error(f"Failed to read workbook: {e}")
    st.exception(e)
    st.stop()

# Show role information
try:
    role = str(deal.iloc[0].get('our_role','') or '').strip().lower()
    issuer = str(deal.iloc[0].get('issuer_company_name','') or '').strip()
    brand = str(deal.iloc[0].get('sender_brand','') or '').strip()
    st.success(f"Role: {role or 'advisor'} • Sender: {brand or 'Atoll'} • Client: {issuer or '(n/a)'}")
except Exception:
    pass

# Create temp directory for outputs
tmpdir = tempfile.mkdtemp()

# Ensure required columns
if "batch_id" not in targets.columns:
    targets["batch_id"] = ""

# On every rerun, prefer the edited version in session:
if "targets_df" in st.session_state:
    targets = st.session_state.targets_df.copy()

# -------------------------
# Quick Test: Enrich + Copy for one firm from the uploaded targets
# -------------------------
import pandas as pd
from investor_personalizer_cli.enrich import enrich_batch
from investor_personalizer_cli.copywriting import write_copy
from investor_personalizer_cli.qc import enforce_dedup

st.markdown("### Quick Test (single target)")

# Build a selectable list of firms that actually exist in the uploaded sheet
firms = sorted([f for f in targets["firm_name"].dropna().astype(str).unique() if f.strip()])

# Optional filter to narrow the dropdown for long lists
col_f1, col_f2 = st.columns([2, 3])
firm_filter = col_f1.text_input("Filter firms (optional)")
if firm_filter:
    firms_filtered = [f for f in firms if firm_filter.lower() in f.lower()]
else:
    firms_filtered = firms

if not firms_filtered:
    st.info("No firms match the current filter.")
else:
    # Persist selection across reruns
    if "quicktest_firm" not in st.session_state:
        st.session_state.quicktest_firm = firms_filtered[0]

    selected_firm = col_f2.selectbox(
        "Pick a firm to test",
        firms_filtered,
        index=(firms_filtered.index(st.session_state.quicktest_firm)
               if st.session_state.quicktest_firm in firms_filtered else 0),
        key="quicktest_firm_select"
    )
    st.session_state.quicktest_firm = selected_firm

    run_test = st.button("Run Quick Test (Enrich → Copy for this firm)")

    if run_test:
        # Grab the first row for this firm
        sub = targets[targets["firm_name"].astype(str) == selected_firm].head(1).copy()
        if sub.empty:
            st.warning("Selected firm not found in the current targets.")
        else:
            # Force a temporary batch_id so enrich logic is happy
            sub.loc[:, "batch_id"] = "TEST01"

            with st.spinner(f"Enriching and generating copy for: {selected_firm}"):
                # Important: pass only the subset to enrich_batch for speed & isolation
                df_enriched = enrich_batch(deal, sub, batch_id="TEST01", settings=settings)

                # Copy: generate opener from the one-row enriched df
                df_copy = write_copy(deal, df_enriched, settings)
                df_copy = enforce_dedup(df_copy, "opening_paragraph")

            st.success("Quick Test complete.")

            # Show enriched facts for inspection
            st.markdown("#### Enriched facts")
            show_cols = [
                "firm_name","person_name","role_title","website","hq_location",
                "strategy_tags","check_size_notes","recent_deal_one_liner","recent_deal_link",
                "sources_cited","why_fit_oneliner","confidence_1to5","last_verified_date"
            ]
            df_display = df_enriched[[c for c in show_cols if c in df_enriched.columns]].copy()
            df_display = sanitize_df(df_display)
            st.dataframe(df_display, use_container_width=True)

            # Show an email preview
            st.markdown("#### Draft email preview")
            row = df_copy.iloc[0].to_dict()
            st.write(f"**Subject A:** {row.get('subject_A','')}")
            st.write(f"**Subject B:** {row.get('subject_B','')}")
            st.write("**Opening Paragraph:**")
            st.write(row.get("opening_paragraph",""))
            st.write(f"**Alt one-liner:** {row.get('alt_one_liner','')}")
            st.write(f"**Personalization rationale:** {row.get('personalization_rationale','')}")
            st.write(f"**Sources cited:** {row.get('sources_cited','')}")

            # Optional downloads for the single test
            col_d1, col_d2 = st.columns(2)
            col_d1.download_button(
                "Download Test Enriched (.xlsx)",
                data=df_to_xlsx_bytes(df_enriched, sheet_name="Enriched"),
                file_name=f"{selected_firm}_Test_Enriched.xlsx",
            )
            col_d2.download_button(
                "Download Test Copy (.xlsx)",
                data=df_to_xlsx_bytes(df_copy, sheet_name="Copy"),
                file_name=f"{selected_firm}_Test_Copy.xlsx",
            )

# -------------------------
# Diagnostics: Test external source for one firm
# -------------------------
    with st.expander("Diagnostics • Test external source for one firm"):
        test_firm = st.selectbox("Pick firm", sorted(targets["firm_name"].dropna().astype(str).unique()))
        if st.button("Test external links"):
            sub = targets[targets["firm_name"].astype(str) == test_firm].iloc[0].to_dict()
            from investor_personalizer_cli.search import pick_links_for_firm
            from investor_personalizer_cli.intelligence import analyze_url_content
            
            links = pick_links_for_firm(sub.get("firm_name",""), sub.get("website",""), settings)
            st.write(f"Mode: {settings.search_mode} • Links found: {len(links)}")
            
            # Show first few links
            for i, u in enumerate(links[:5]):
                st.write(f"{i+1}. {u}")
                
                # If intelligence mode, analyze the first link
                if settings.search_mode == "INTELLIGENT" and i == 0:
                    with st.spinner("Analyzing content..."):
                        analysis = analyze_url_content(u, settings)
                        if analysis:
                            st.success(f"Content Type: {analysis.content_type}")
                            st.info(f"Relevance Score: {analysis.relevance_score:.2f}")
                            st.info(f"Deal Type: {analysis.deal_type}")
                            if analysis.deal_size:
                                st.info(f"Deal Size: {analysis.deal_size}")
                            st.text(f"Summary: {analysis.summary}")
                        else:
                            st.warning("Could not analyze content")

st.success(f"Loaded {len(targets)} targets.")
st.dataframe(targets.head(10), use_container_width=True)


st.markdown("#### 2) Auto-batch (optional)")
if st.button("Auto-assign batch IDs (overwrite)"):
    n = len(targets)
    ids = [f"B{(i // batch_size) + 1:02d}" for i in range(n)]
    targets["batch_id"] = ids
    # save back to session
    st.session_state.targets_df = targets.copy()
    st.success(f"Overwrote batch_id for all {n} rows, groups of {batch_size}.")
    st.dataframe(targets.head(15), use_container_width=True)
    # quick summary:
    st.write("Batch counts:", targets["batch_id"].value_counts().sort_index().to_dict())

# Batch controls
st.markdown("#### 3) Choose a batch and action")
batches = sorted([to_str_or_empty(b) for b in targets["batch_id"].dropna().unique() if to_str_or_empty(b)])
if not batches:
    st.warning("No batch_id values found. Click 'Auto-assign batch IDs' or add them in Excel, then re-upload.")
    st.stop()

if "selected_batch" not in st.session_state and batches:
    st.session_state.selected_batch = batches[0]

batch_id = st.selectbox("Select batch_id", batches, index=(batches.index(st.session_state.selected_batch) if st.session_state.selected_batch in batches else 0), key="batch_picker")
st.session_state.selected_batch = batch_id
ok, found, perfect = _validate_batch(targets, batch_id, batch_size)
st.write(f"Batch **{batch_id}** has **{found}** rows (target {batch_size}).")
if ok and not perfect:
    st.warning(f"Proceeding with {found} rows (partial batch).")

# Debug info for batch selection
with st.expander("🔍 Batch Selection Debug Info"):
    st.write(f"**Selected batch:** {batch_id}")
    st.write(f"**Available batches:** {batches}")
    st.write(f"**Batch validation:** ok={ok}, found={found}, perfect={perfect}")
    if found > 0:
        batch_data = targets[targets["batch_id"] == batch_id]
        st.write(f"**Sample batch data:**")
        try:
            show_cols = ["firm_name", "person_name", "website"]
            st.dataframe(safe_show(batch_data, show_cols).head(3))
        except Exception:
            st.dataframe(batch_data.head(3))
    else:
        st.write("**No data found for this batch!**")
        st.write("**All batch IDs in targets:**")
        all_batches = targets["batch_id"].value_counts()
        st.dataframe(all_batches)

col1, col2, col3, col4, col5 = st.columns(5)
do_enrich = col1.button("Enrich only")
do_copy   = col2.button("Copy only")
do_all    = col3.button("Run both")
test_firm = col4.button("Test one firm")
smoke_test = col5.button("Full batch smoke test (log everything)")

# Extra: Run ALL batches (series)
colA, colB = st.columns(2)
run_all_btn = colA.button("Run ALL batches (series)")

def do_enrich_run():
    if not ok:
        st.error(f"No rows found for {batch_id}.")
        return None
    with st.spinner(f"Enriching {batch_id} ({found} rows)…"):
        df = enrich_batch(deal, targets, batch_id, settings)
    
    st.info(f"🔍 **Enrichment Debug Info:**")
    st.write(f"- Input targets for batch {batch_id}: {found} rows")
    st.write(f"- Output enriched data: {len(df)} rows")
    
    if len(df) == 0:
        st.error("❌ Enrichment returned empty DataFrame!")
        st.write("**Debug info:**")
        st.write(f"- Batch ID: {batch_id}")
        st.write(f"- Available batch IDs in targets: {sorted(targets['batch_id'].dropna().unique())}")
        st.write("**Sample targets data:**")
        batch_targets = targets[targets["batch_id"] == batch_id]
        st.dataframe(batch_targets.head(3))
        return None
    
    out_xlsx = os.path.join(tmpdir, f"{batch_id}_Enriched.xlsx")
    out_tsv  = os.path.join(tmpdir, f"{batch_id}_Enriched.tsv")
    write_enriched_tsv(df, out_tsv)
    write_excel(df, out_xlsx, sheet_name=batch_id)
    st.success(f"✅ Enrichment done. {len(df)} rows generated.")
    st.download_button("Download Enriched .xlsx", data=open(out_xlsx, "rb").read(), file_name=os.path.basename(out_xlsx))
    st.download_button("Download Enriched .tsv",  data=open(out_tsv,  "rb").read(), file_name=os.path.basename(out_tsv))
    
    with st.expander("Crawl log (top sources per target)"):
        # show a 3-column preview: firm_name, recent_deal_link, sources_cited
        cols = ["firm_name","recent_deal_link","sources_cited"]
        show = safe_show(df, cols).copy()
        st.dataframe(show, use_container_width=True)
    
    with st.expander("Diagnostics (counts per target)"):
        import pandas as pd
        # these columns are already returned by enrich: sources_cited, recent_deal_link
        diag = safe_show(df, ["firm_name","recent_deal_link","sources_cited"]).copy()
        diag["press_link?"] = diag["recent_deal_link"].str.contains("reuters|businesswire|globenewswire|prnewswire|bisnow|globest|therealdeal|costar|bloomberg|ft|wsj|nytimes", case=False, na=False)
        st.dataframe(diag, use_container_width=True)
    
    df = sanitize_df(df)
    st.dataframe(df, use_container_width=True)
    return df

def do_copy_run(enriched_df: pd.DataFrame):
    st.info(f"🔍 **Copy Debug Info:**")
    st.write(f"- Enriched DataFrame: {len(enriched_df)} rows")
    st.write(f"- Deal DataFrame: {len(deal)} rows")
    st.write(f"- Batch ID: {batch_id}")
    
    if len(enriched_df) == 0:
        st.error("❌ Enriched DataFrame is empty! Cannot generate copy.")
        return
    
    # Show copy input diagnostics
    with st.expander("Copy — input payload (first 1–2 targets)"):
        preview_cols = ["target_id","firm_name","person_name","strategy_tags","recent_deal_one_liner","recent_deal_link","why_fit_oneliner","sources_cited"]
        df_preview = enriched_df[preview_cols].head(2).copy()
        df_preview = sanitize_df(df_preview)
        st.dataframe(df_preview, use_container_width=True)

    with st.expander("Deal context used for copy"):
        from investor_personalizer_cli.copywriting import _deal_fields
        st.json(_deal_fields(deal))
    
    with st.expander("Copy — raw JSON debug files"):
        import glob
        files = sorted(glob.glob("/app/build/debug/copy_*.json"))[-5:]
        st.write(files if files else "No debug files yet.")

    # Validate copy input
    required_cols = ["target_id","firm_name","person_name",
                     "strategy_tags","recent_deal_one_liner","recent_deal_link",
                     "why_fit_oneliner","sources_cited"]
    missing = [c for c in required_cols if c not in enriched_df.columns]
    if missing:
        st.error(f"Enriched is missing required columns: {missing}")
        st.stop()
    if enriched_df.empty:
        st.error("Enriched is empty — copy cannot run.")
        st.stop()
    st.info(f"Copy input rows: {len(enriched_df)}")
    st.dataframe(enriched_df[required_cols].head(3), use_container_width=True)
    
    # Minimal inputs copy needs
    must_have = ["target_id","firm_name","person_name","recent_deal_one_liner","recent_deal_link","strategy_tags","why_fit_oneliner"]
    bad = enriched_df[enriched_df[must_have].isna().any(axis=1) | (enriched_df[must_have]=="").any(axis=1)]
    if not bad.empty:
        st.warning(f"Enrichment thin for {len(bad)} targets. Will auto-research again for those.")
        # re-enrich only these rows with a stricter pass (e.g., FORCE press search)
        # Example: settings.search_mode = "SERPAPI" (already); optionally raise timeout:
        saved_mode = settings.search_mode
        settings.http_timeout_secs = max(settings.http_timeout_secs, 30)
        
        # re-run enrich_target for the 'bad' subset
        from investor_personalizer_cli.enrich import enrich_target
        re_enriched = []
        for _, row in bad.iterrows():
            try:
                enriched_row = enrich_target(row.to_dict(), settings)
                re_enriched.append(enriched_row)
            except Exception as e:
                st.warning(f"Re-enrichment failed for {row.get('target_id', 'unknown')}: {e}")
                re_enriched.append(row.to_dict())  # keep original if re-enrichment fails
        
        if re_enriched:
            # splice back into df_en
            re_enriched_df = pd.DataFrame(re_enriched)
            # remove the bad rows and add the re-enriched ones
            enriched_df = pd.concat([
                enriched_df[~enriched_df["target_id"].isin(bad["target_id"])],
                re_enriched_df
            ], ignore_index=True)
            st.success(f"Re-enriched {len(re_enriched)} targets with stricter settings.")
        
        settings.search_mode = saved_mode

    # Right before write_copy(...)
    copy_input_df, input_issues, payload_path = _freeze_copy_input(enriched_df)
    if input_issues:
        st.warning(f"Copy input issues: {input_issues}")
    with st.expander("Copy — input payload (first 3)"):
        st.dataframe(copy_input_df.head(3), use_container_width=True)
    st.caption(f"Saved copy payload: {payload_path}")

    with st.spinner(f"Generating copy for {batch_id}..."):
        copy_df = write_copy(deal, enriched_df, settings)
        st.info(f"✅ Copy generation: {len(copy_df)} rows")
        
        if len(copy_df) == 0:
            st.error("❌ Copy generation returned empty DataFrame!")
            st.write("**Debug info:**")
            st.write("- Check if OpenAI API key is set")
            st.write("- Check if enriched data has required fields")
            st.write("**Sample enriched data:**")
            st.dataframe(enriched_df.head(3))
            return
        
        copy_df = enforce_dedup(copy_df, "opening_paragraph")
        st.info(f"✅ After deduplication: {len(copy_df)} rows")
        
        # 1) attach firm/person/email
        meta = enriched_df[["batch_id","target_id","firm_name","person_name","email"]].drop_duplicates("target_id")
        
        # 2) left-merge BOTH ways for safety (whichever is larger wins)
        copy_full = copy_df.merge(meta, on="target_id", how="left")
        missing_from_copy = meta[~meta["target_id"].isin(copy_df["target_id"])]
        if not missing_from_copy.empty:
            # fill gaps so the table still shows all targets (with empty copy fields)
            blanks = missing_from_copy.assign(
                subject_A="", subject_B="", opening_paragraph="", alt_one_liner="",
                personalization_rationale="", sources_cited="", 
                self_score_relevance_1to5="", self_score_specificity_1to5="",
                self_score_tone_1to5="", risk_flags="missing_copy"
            )
            copy_full = pd.concat([copy_full, blanks], ignore_index=True)
        
        # 3) status flag
        req = ["subject_A","subject_B","opening_paragraph"]
        copy_full["copy_status"] = copy_full.apply(
            lambda r: "ok" if all(str(r.get(k,"")).strip() for k in req)
                      else ("fallback" if str(r.get("risk_flags","")).startswith(("fallback","template_fallback")) else "missing"),
            axis=1
        )
        
        # Show copy status by target
        with st.expander("Copy status by target"):
            cols = ["target_id","firm_name","person_name","copy_status","subject_A","opening_paragraph"]
            show = safe_show(copy_full, cols)
            show = sanitize_df(show)
            st.dataframe(show, use_container_width=True)
        
        # Retry failed only button
        failed_ids = copy_full.loc[copy_full["copy_status"]!="ok","target_id"].tolist()
        if failed_ids:
            if st.button(f"Retry failed only ({len(failed_ids)})"):
                sub_en = enriched_df[enriched_df["target_id"].isin(failed_ids)].copy()
                retried = write_copy(deal, sub_en, settings)
                retried = retried.merge(meta, on="target_id", how="left")  # attach meta
                # recompute status
                req = ["subject_A","subject_B","opening_paragraph"]
                retried["copy_status"] = retried.apply(
                    lambda r: "ok" if all(str(r.get(k,"")).strip() for k in req)
                              else ("fallback" if str(r.get("risk_flags","")).startswith(("fallback","template_fallback")) else "missing"),
                    axis=1
                )
                # replace old rows
                copy_full = pd.concat([
                    copy_full[~copy_full["target_id"].isin(retried["target_id"])],
                    retried
                ], ignore_index=True).sort_values("target_id")
                st.success("Retried failed targets.")
        
        # Use copy_full for final output
        out = copy_full
        st.info(f"Copy rows produced: {len(copy_full)} (includes all targets)")
        
    out_xlsx = os.path.join(tmpdir, f"{batch_id}_Output.xlsx")
    out_tsv  = os.path.join(tmpdir, f"{batch_id}_Output.tsv")
    write_enriched_tsv(out, out_tsv)
    write_excel(out, out_xlsx, sheet_name=batch_id)
    
    if out.empty:
        st.error("Copy output is empty. The model likely returned no rows or dropped target_id. Try again or run Quick Test for one firm to inspect.")
    else:
        st.success(f"Generated {len(out)} rows of copy.")
    
    st.download_button("Download Output .xlsx", data=open(out_xlsx, "rb").read(), file_name=os.path.basename(out_xlsx))
    st.download_button("Download Output .tsv",  data=open(out_tsv,  "rb").read(), file_name=os.path.basename(out_tsv))
    out = sanitize_df(out)
    st.dataframe(out, use_container_width=True)

try:
    if smoke_test:
        st.info("Running Enrich → Copy with debug dumps and small LLM batches…")
        df_en = enrich_batch(deal, targets, batch_id, settings)
        st.write(f"Enriched rows: {len(df_en)}")
        df_cp = write_copy(deal, df_en, settings)
        st.write(f"Copy rows: {len(df_cp)}")
        df_cp = sanitize_df(df_cp)
        st.dataframe(df_cp.head(3), use_container_width=True)
    
    if do_enrich:
        df = do_enrich_run()

    if do_copy:
        # If user clicks Copy only without enriching first, enrich on the fly for this batch
        df = df if 'df' in locals() and isinstance(df, pd.DataFrame) else do_enrich_run()
        if isinstance(df, pd.DataFrame):
            do_copy_run(df)

    if test_firm:
        # Test link collection for debugging
        if len(targets) > 0:
            test_row = targets.iloc[0]
            firm = to_str_or_empty(test_row.get('firm_name', ''))
            website = to_str_or_empty(test_row.get('website', ''))
            
            st.write(f"**Testing link collection for:** {firm}")
            st.write(f"**Website:** {website}")
            
            # Test SITE_ONLY
            from investor_personalizer_cli.search import site_only_links, bing_search, serpapi_search
            site_links = site_only_links(website, settings)
            st.write(f"**SITE_ONLY links ({len(site_links)}):**")
            for i, link in enumerate(site_links[:5], 1):
                st.write(f"{i}. {link}")
            
            # Test external search if keys available
            if settings.search_mode == "BING" and settings.bing_key:
                bing_links = bing_search(firm, website, settings)
                st.write(f"**BING links ({len(bing_links)}):**")
                for i, link in enumerate(bing_links[:5], 1):
                    st.write(f"{i}. {link}")
            elif settings.search_mode == "SERPAPI" and settings.serpapi_key:
                serp_links = serpapi_search(firm, website, settings)
                st.write(f"**SERPAPI links ({len(serp_links)}):**")
                for i, link in enumerate(serp_links[:5], 1):
                    st.write(f"{i}. {link}")
            else:
                st.write(f"**External search:** No key for {settings.search_mode}")
            
            # Test final merged result
            from investor_personalizer_cli.search import pick_links_for_firm
            final_links = pick_links_for_firm(firm, website, settings)
            st.write(f"**Final merged links ({len(final_links)}):**")
            for i, link in enumerate(final_links[:5], 1):
                st.write(f"{i}. {link}")
        else:
            st.warning("No targets available for testing")

    if do_all:
        df = do_enrich_run()
        if isinstance(df, pd.DataFrame):
            do_copy_run(df)

    if run_all_btn:
        with st.spinner("Running all batches…"):
            if consolidated:
                zip_bytes, skipped, df_enriched, df_copy = run_all_batches_consolidated(deal, targets, batch_size, settings, tmpdir)
            else:
                zip_bytes, skipped = run_all_batches(deal, targets, batch_size, settings, tmpdir)
        if skipped:
            st.warning("Batches processed with non-standard sizes: " + "; ".join([f"{b}({n})" for b, n in skipped]))
        st.success("All batches completed.")
        
        if consolidated:
            with st.expander("Crawl log (consolidated sources)"):
                # show a 3-column preview: firm_name, recent_deal_link, sources_cited
                cols = ["firm_name","recent_deal_link","sources_cited"]
                show = df_enriched[cols].copy()
                show = sanitize_df(show)
                st.dataframe(show, use_container_width=True)
            
            with st.expander("Diagnostics (consolidated counts per target)"):
                import pandas as pd
                # these columns are already returned by enrich: sources_cited, recent_deal_link
                diag = safe_show(df_enriched, ["firm_name","recent_deal_link","sources_cited"]).copy()
                diag["press_link?"] = diag["recent_deal_link"].str.contains("reuters|businesswire|globenewswire|prnewswire|bisnow|globest|therealdeal|costar|bloomberg|ft|wsj|nytimes", case=False, na=False)
                diag = sanitize_df(diag)
                st.dataframe(diag, use_container_width=True)
            
            with st.expander("Copy (consolidated) — sample"):
                cols = ["batch_id","target_id","firm_name","person_name","copy_status","subject_A","opening_paragraph"]
                st.dataframe(safe_show(df_copy, cols).head(10), use_container_width=True)
        
        if consolidated:
            st.download_button("Download consolidated ZIP (xlsx + tsv + Outlook CSV)", data=zip_bytes, file_name="All_Batches_Consolidated.zip")
        else:
            st.download_button("Download ALL batches (ZIP)", data=zip_bytes, file_name="All_Batches.zip")

except Exception as e:
    st.error("An error occurred during processing.")
    st.exception(e)
    st.text("Traceback:\n" + traceback.format_exc())