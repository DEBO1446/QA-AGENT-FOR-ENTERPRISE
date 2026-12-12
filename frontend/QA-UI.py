
import requests
import streamlit as st

# ---------- Config: edit these if your backend differs ----------
DEFAULT_BACKEND = "http://127.0.0.1:8000"
UPLOAD_PATH = "/uploaddocument"
ASK_PATH = "/query"
UPLOAD_USER_FIELD = "user_id"
QUERY_PARAM = "Query"
ASK_USER_PARAM = "userid"
TIMEOUT = 180
# -----------------------------------------------------------------

st.set_page_config(page_title="ZORO QA AGENT", page_icon="📄", layout="wide")

st.session_state.setdefault("messages", [])
st.session_state.setdefault("last_doc", None)


def api_error(resp):
    try:
        return resp.json().get("detail", resp.text)
    except Exception:
        return resp.text


def pick(data, *keys):
    for k in keys:
        if isinstance(data, dict) and data.get(k):
            return data[k]
    return None


# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("⚙️ Settings")
    user_id = st.text_input("User ID", placeholder="Enter your user ID").strip()
    st.caption("Only approved user IDs can use the chat.")

    st.divider()
    st.subheader("Upload a document")
    st.caption("PDF files only.")
    pdf = st.file_uploader("Choose a PDF", type="pdf")

    if st.button("Index document", type="primary", disabled=not (pdf and user_id)):
        try:
            with st.spinner("Reading, chunking and embedding..."):
                r = requests.post(
                    DEFAULT_BACKEND + UPLOAD_PATH,
                    files={"file": (pdf.name, pdf.getvalue(), "application/pdf")},
                    data={UPLOAD_USER_FIELD: user_id},
                    timeout=TIMEOUT,
                )
            if r.ok:
                info = r.json()
                st.session_state.last_doc = info
                st.success(
                    f"Indexed {info.get('chunks', '?')} chunks "
                    f"from {info.get('pages', '?')} pages."
                )
            else:
                st.error(f"Upload failed ({r.status_code}): {api_error(r)}")
        except requests.exceptions.RequestException as e:
            st.error(f"Cannot reach backend: {e}")

    if st.session_state.last_doc:
        d = st.session_state.last_doc
        st.info(f"Last upload: **{d.get('filename', 'document')}**")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------- Main ----------------
st.title("📄 ZORO QA AGENT")
st.caption("Ask questions about your uploaded PDFs. Answers come with page references.")


def show_sources(sources, pages):
    if pages:
        st.caption("Pages: " + ", ".join(str(p) for p in pages))
    if sources:
        with st.expander("Sources"):
            for s in sources:
                label = f"{s.get('filename', 'document')} - page {s.get('page', '?')}"
                if s.get("score") is not None:
                    label += f"  (score {float(s['score']):.2f})"
                st.markdown(f"**{label}**")
                st.write(s.get("text", ""))


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_sources(m.get("sources"), m.get("pages"))

question = st.chat_input("Ask a question about your document")

if question:
    if not user_id:
        st.warning("Enter your User ID in the sidebar first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                r = requests.post(
                    DEFAULT_BACKEND + ASK_PATH,
                    params={QUERY_PARAM: question, ASK_USER_PARAM: user_id},
                    timeout=TIMEOUT,
                )
            if r.status_code == 403:
                msg = "You are not permitted to use this chat."
                st.error(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})
            elif not r.ok:
                msg = f"Error {r.status_code}: {api_error(r)}"
                st.error(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})
            else:
                data = r.json()
                answer = pick(data, "answer", "llm_summarization", "result", "response", "summary")
                sources = pick(data, "sources", "details") or []
                pages = pick(data, "pages")
                if not pages and sources:
                    pages = sorted({s.get("page") for s in sources if s.get("page")})
                if not answer:
                    answer = ("The backend returned no answer field. "
                              "See the raw response below to find out why.")
                    st.markdown(answer)
                    with st.expander("Raw backend response (debug)", expanded=True):
                        st.write(data)
                else:
                    st.markdown(answer)
                show_sources(sources, pages)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer,
                     "sources": sources, "pages": pages}
                )
        except requests.exceptions.RequestException as e:
            msg = f"Cannot reach backend: {e}"
            st.error(msg)
            st.session_state.messages.append({"role": "assistant", "content": msg})
