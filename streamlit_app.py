# app.py
# Streamlit + Snowflake Document AI + Cortex Q&A for a single uploaded invoice

import streamlit as st
from snowflake.snowpark.context import get_active_session
import pandas as pd
import json, io, re, uuid
from datetime import datetime

# ==================== CONFIG ====================
st.set_page_config(page_title="Invoice Intelligence AI", layout="wide")
session = get_active_session()

# ---- Snowflake names (EDIT THESE TO MATCH YOUR ENV) ----
DB = "CLINICAL_TRIALS_DB"
SCHEMA = "APP"
TABLE_INVOICES = f"{DB}.{SCHEMA}.INVOICES"
TABLE_CONTRACTS = f"{DB}.{SCHEMA}.CONTRACT"
STAGE_INVOICE_FILES = f"{DB}.{SCHEMA}.INVOICE_FILES"   # must exist
DOC_AI_MODEL_BUILD = "CLINICAL_TRIALS_DB.APP.INVOICE_MODEL"  # <-- your Document AI model build
CORTEX_MODEL = "mistral-large2"  # used for chat over the uploaded doc

# ==================== HELPERS ====================
def escape_sql(s: str) -> str:
    return (s or "").replace("'", "''")

def safe_name(name: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-")
    return f"{uuid.uuid4().hex[:12]}_{base or 'invoice.pdf'}"

def parse_float(val: str) -> float:
    try:
        val = (val or "").replace("$", "").replace(",", "").strip()
        return float(val) if val else 0.0
    except Exception:
        return 0.0

def get_presigned_url(stage: str, fname: str) -> str:
    row = session.sql(
        f"SELECT GET_PRESIGNED_URL('@{stage}', '{escape_sql(fname)}') AS URL"
    ).collect()[0]
    return row["URL"]

def docai_predict(stage: str, fname: str) -> dict:
    """Call the published Document AI model build with !PREDICT on a staged file."""
    sql = f"""
        SELECT {DOC_AI_MODEL_BUILD}!PREDICT(
            GET_PRESIGNED_URL('@{stage}', '{escape_sql(fname)}'),
            1
        ) AS JSON_OUT
    """
    return session.sql(sql).collect()[0]["JSON_OUT"]

def ai_parse_text(stage: str, fname: str) -> str:
    """
    Get OCR/plain text from the PDF for chat Q&A.
    Tries common shapes from AI_PARSE_DOCUMENT output.
    """
    sql = f"""
        SELECT AI_PARSE_DOCUMENT(
            GET_PRESIGNED_URL('@{stage}', '{escape_sql(fname)}')
        ) AS DOC
    """
    doc = session.sql(sql).collect()[0]["DOC"] or {}
    # Try the most common layouts
    if isinstance(doc, dict):
        if "text" in doc and isinstance(doc["text"], str):
            return doc["text"]
        if "content" in doc and isinstance(doc["content"], str):
            return doc["content"]
        if "pages" in doc and isinstance(doc["pages"], list):
            parts = []
            for p in doc["pages"]:
                if isinstance(p, dict):
                    if "text" in p and isinstance(p["text"], str):
                        parts.append(p["text"])
                    elif "content" in p and isinstance(p["content"], str):
                        parts.append(p["content"])
            if parts:
                return "\n\n".join(parts)
    return ""  # fallback

def cortex_answer_on_invoice(context_text: str, extracted: dict, question: str) -> str:
    """Use Cortex LLM to answer based on extracted JSON + parsed text."""
    # Keep prompt compact; include extracted JSON and a trimmed text snippet
    extracted_json = json.dumps(extracted, indent=2)
    snippet = context_text[:12000]  # guardrail on token size
    prompt = f"""You are a meticulous financial analyst.
Use ONLY the data below from a single invoice to answer the user's question.
If the answer isn't clearly supported, say what is missing.

=== Extracted Fields (from Document AI) ===
{extracted_json}

=== Invoice Text (OCR/parsed) ===
{snippet}

Question: {question}

Answer clearly with concrete numbers and short reasoning."""
    row = session.sql(f"""
        SELECT SNOWFLAKE.CORTEX.COMPLETE(
            '{CORTEX_MODEL}',
            '{escape_sql(prompt)}'
        ) AS RESP
    """).collect()[0]
    return row["RESP"]

# ==================== STATE ====================
if "uploaded" not in st.session_state:
    st.session_state.uploaded = False
if "staged_name" not in st.session_state:
    st.session_state.staged_name = None
if "extracted" not in st.session_state:
    st.session_state.extracted = {}
if "doc_text" not in st.session_state:
    st.session_state.doc_text = ""

# ==================== HEADER KPIs ====================
st.title("🧾 Invoice Intelligence AI")
st.caption("Snowflake Document AI + Cortex")

try:
    invoices_count = session.sql(
        f"SELECT COUNT(*) AS CNT FROM {TABLE_INVOICES}"
    ).collect()[0]["CNT"]
    total_amount = session.sql(
        f"SELECT COALESCE(SUM(total_amount),0) AS TOTAL FROM {TABLE_INVOICES}"
    ).collect()[0]["TOTAL"]
except Exception:
    invoices_count, total_amount = 0, 0

c1, c2, c3 = st.columns(3)
c1.metric("📄 Invoices in DB", invoices_count)
c2.metric("💰 Total Amount", f"${float(total_amount):,.0f}")
c3.metric("⚙️ Parser", "Snowflake Document AI")

# ==================== TABS ====================
tab1, tab2, tab3 = st.tabs(["📤 Upload & Parse (Document AI)", "🔍 Smart Matching", "💬 Ask the Invoice"])

# ==================== TAB 1: UPLOAD & DOCUMENT AI ====================
with tab1:
    st.subheader("Upload Invoice PDFs")
    st.info("💡 Upload a PDF. We'll stage it, parse with **Document AI (!PREDICT)**, and show extracted fields.")

    upl = st.file_uploader("Choose a PDF invoice", type=["pdf"], key="uploader_invoice_pdf")
    if upl:
        st.success(f"✅ Uploaded: {upl.name}")

        with st.expander("File Details"):
            st.write(f"- Size: {len(upl.getvalue())/1024:.1f} KB")
            st.write(f"- Type: {upl.type}")

        if st.button("🔬 Parse with Document AI", type="primary", key="btn_docai_parse"):
            with st.spinner("Staging & parsing with Document AI..."):
                try:
                    # 1) Upload to stage with a safe, unique name
                    staged_name = safe_name(upl.name)
                    session.file.put_stream(
                        io.BytesIO(upl.getvalue()),
                        f"@{STAGE_INVOICE_FILES}/{staged_name}",
                        overwrite=True
                    )
                    # Verify
                    if not session.sql(f"LIST @{STAGE_INVOICE_FILES}/{staged_name}").collect():
                        raise FileNotFoundError(f"File not on stage: @{STAGE_INVOICE_FILES}/{staged_name}")

                    # 2) Document AI model build inference
                    payload = docai_predict(STAGE_INVOICE_FILES, staged_name)

                    # Map your model's Values. (Adjust keys if your model uses different names.)
                    extracted = {
                        "invoice_number": (payload.get("invoice_number", [{}])[0].get("value")
                                           if isinstance(payload.get("invoice_number"), list) else None),
                        "vendor_name": (payload.get("vendor_name", [{}])[0].get("value")
                                        if isinstance(payload.get("vendor_name"), list) else None),
                        "total_amount": (payload.get("total_amount", [{}])[0].get("value")
                                         if isinstance(payload.get("total_amount"), list) else None),
                        "invoice_date": (payload.get("invoice_date", [{}])[0].get("value")
                                         if isinstance(payload.get("invoice_date"), list) else None),
                        "po_number": (payload.get("po_number", [{}])[0].get("value")
                                      if isinstance(payload.get("po_number"), list) else None),
                        "payment_terms": (payload.get("payment_terms", [{}])[0].get("value")
                                          if isinstance(payload.get("payment_terms"), list) else None),
                    }

                    # 3) Optional: full text for Q&A
                    text_blob = ai_parse_text(STAGE_INVOICE_FILES, staged_name)

                    # 4) Persist to session_state
                    st.session_state.uploaded = True
                    st.session_state.staged_name = staged_name
                    st.session_state.extracted = extracted
                    st.session_state.doc_text = text_blob

                    st.success("✅ Document AI extraction complete!")

                    # Display
                    amt_val = parse_float(extracted.get("total_amount"))
                    colA, colB = st.columns(2)
                    with colA:
                        st.metric("Invoice #", extracted.get("invoice_number") or "—")
                        st.metric("Vendor", extracted.get("vendor_name") or "—")
                        st.metric("Amount", f"${amt_val:,.2f}")
                        st.metric("Date", extracted.get("invoice_date") or "—")
                    with colB:
                        st.metric("PO #", extracted.get("po_number") or "—")
                        st.metric("Payment Terms", extracted.get("payment_terms") or "—")
                        st.metric("Staged File", st.session_state.staged_name or "—")
                        st.metric("Text Extracted", "Yes" if text_blob else "No")

                    with st.expander("🤖 Raw JSON from Document AI (!PREDICT)"):
                        st.json(payload)

                    # Save to DB (optional)
                    if st.button("💾 Save to INVOICES", type="primary", key="btn_save_invoice"):
                        session.sql(f"""
                            INSERT INTO {TABLE_INVOICES}
                                (invoice_number, vendor_name, total_amount, invoice_date, po_number)
                            VALUES
                                ('{escape_sql(extracted.get('invoice_number') or 'UNK')}',
                                 '{escape_sql(extracted.get('vendor_name') or 'Unknown')}',
                                 {amt_val},
                                 '{escape_sql(extracted.get('invoice_date') or '2024-01-01')}',
                                 '{escape_sql(extracted.get('po_number') or 'N/A')}')
                        """).collect()
                        st.success("✅ Saved to INVOICES table!")

                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    import traceback; 
                    with st.expander("🔍 Debug Info"): st.code(traceback.format_exc())

# ==================== TAB 2: SMART MATCHING (optional) ====================
with tab2:
    st.subheader("AI-Powered Invoice → Contract Matching")
    st.caption("Uses Cortex LLM given the invoice fields and your CONTRACT table (optional).")

    try:
        inv_df = session.sql(f"""
            SELECT invoice_number, vendor_name, total_amount, po_number, invoice_date
            FROM {TABLE_INVOICES}
            ORDER BY invoice_date DESC
            LIMIT 10
        """).to_pandas()
        con_df = session.sql(f"SELECT * FROM {TABLE_CONTRACTS}").to_pandas()

        c1, c2 = st.columns(2)
        with c1:
            st.write("### Recent Invoices")
            st.dataframe(inv_df, use_container_width=True, height=280)
        with c2:
            st.write("### Contracts")
            st.dataframe(con_df, use_container_width=True, height=280)

        if st.button("🤖 Run Matching", type="primary", key="btn_run_match"):
            with st.spinner("Matching with Cortex..."):
                matches = []
                for _, row in inv_df.head(3).iterrows():
                    contracts_text = con_df.to_string(index=False)
                    prompt = f"""Match the invoice to the best contract.

Invoice:
Vendor={row['vendor_name']}, PO={row['po_number']}, Amount={row['total_amount']}

Contracts:
{contracts_text}

Return JSON only: {{"matched": true/false, "confidence": 0-100, "reason": "short reason"}}"""
                    res = session.sql(f"""
                        SELECT SNOWFLAKE.CORTEX.COMPLETE(
                            '{CORTEX_MODEL}',
                            '{escape_sql(prompt)}'
                        ) AS RESP
                    """).collect()[0]["RESP"]
                    start, end = res.find("{"), res.rfind("}") + 1
                    try:
                        data = json.loads(res[start:end]) if start >= 0 else {}
                    except Exception:
                        data = {}
                    matches.append({
                        "Invoice": row["invoice_number"],
                        "Vendor": row["vendor_name"],
                        "Status": "✅ Matched" if data.get("matched") else "⚠️ No Match",
                        "Confidence": f"{data.get('confidence', 0)}%",
                        "Reason": data.get("reason", "N/A")
                    })
                st.dataframe(pd.DataFrame(matches), use_container_width=True)
    except Exception as e:
        st.info("Optional section. Fill tables first if empty.")
        st.caption(str(e))

# ==================== TAB 3: CHAT — ASK THE JUST-UPLOADED INVOICE ====================
with tab3:
    st.subheader("💬 Ask the Invoice")
    st.info("Ask questions about the **most recently uploaded** invoice. The assistant uses the extracted fields and the parsed text.")

    if "chat" not in st.session_state:
        st.session_state.chat = [
            {"role": "assistant", "content": "Hi! Upload an invoice in Tab 1, then ask me things like 'What is the total?' or 'What is the PO number?'."}
        ]

    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input("Ask about the uploaded invoice…")
    if user_q:
        with st.chat_message("user"):
            st.markdown(user_q)
        st.session_state.chat.append({"role": "user", "content": user_q})

        with st.chat_message("assistant"):
            if not st.session_state.uploaded:
                ans = "I don't have an uploaded invoice yet. Please upload and parse one in Tab 1 first."
                st.markdown(ans)
                st.session_state.chat.append({"role": "assistant", "content": ans})
            else:
                with st.spinner("Thinking…"):
                    try:
                        answer = cortex_answer_on_invoice(
                            st.session_state.doc_text or "",
                            st.session_state.extracted or {},
                            user_q
                        )
                        st.markdown(answer)
                        st.session_state.chat.append({"role": "assistant", "content": answer})
                    except Exception as e:
                        err = f"Sorry—couldn't analyze just now: {e}"
                        st.markdown(err)
                        st.session_state.chat.append({"role": "assistant", "content": err})

# ==================== FOOTER ====================
st.markdown("---")
st.caption("Built with ❄️ Snowflake Document AI (model build) + AI_PARSE_DOCUMENT + Cortex LLM")
