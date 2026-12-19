"""
Resume classifier and placement assistant (Streamlit).

Tabs
    Resume analysis     classify one resume, skill gaps, ATS audit, keyword attribution
    Batch screening     rank many resumes against one open role, export CSV
    Roles and skills    the skill list behind each of the 20 job categories
    Models              side-by-side results for the six trained classifiers
    Live openings       current job listings fetched on request (see live_jobs.py)
    Placement chatbot   drives, companies, eligibility, interview preparation

Run:  streamlit run app.py
"""

import os
import io
import json
import joblib
import pandas as pd
import pdfplumber
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

import nlp_engine
import chatbot_engine
import live_jobs
import train_model

# Streamlit 1.50+ replaced use_container_width with width="stretch"; support both.
_ST_VER = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
STRETCH = {"width": "stretch"} if _ST_VER >= (1, 51) else {"use_container_width": True}

MODEL_DIR = "models"
JOB_DESC_FILE = "job_descriptions.csv"
SAMPLE_DIR = "sample_resumes"
DEFAULT_MODEL = train_model.DEFAULT_MODEL
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
_KB_CANDIDATES = [
    os.path.join(_APP_DIR, "data", "placement_data.json"),
    os.path.join(_APP_DIR, "placement_data.json"),
    os.path.join("data", "placement_data.json"),
]
PLACEMENT_KB = next((p for p in _KB_CANDIDATES if os.path.exists(p)), _KB_CANDIDATES[0])

# Palette used by both the CSS and the charts. It follows the active Streamlit theme,
# so the app is readable in light and dark mode (st.context.theme needs Streamlit 1.46+).
def _is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


DARK = _is_dark()
if DARK:
    INK, MUTED, RULE, SURFACE = "#E8ECEA", "#9BA5AD", "#3B444C", "#161B22"
    GREEN, GREEN_SOFT = "#6FBF9F", "#2C4A3F"
    BRICK, AMBER = "#E58F7E", "#DDA94A"
    PAGE_BG = "#0E1117"
else:
    INK, MUTED, RULE, SURFACE = "#22272E", "#5E6770", "#CDD3D0", "#FFFFFF"
    GREEN, GREEN_SOFT = "#1F5C46", "#B9CEC4"
    BRICK, AMBER = "#9C3D2E", "#8A6100"
    PAGE_BG = "#F2F4F3"
GREEN_FILL = "rgba(111,191,159,0.18)" if DARK else "rgba(31,92,70,0.15)"

st.set_page_config(page_title="Resume classifier", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea {{ font-family: 'Public Sans', sans-serif; }}
h1, h2, h3, h4 {{ font-weight: 700; letter-spacing: -0.01em;  }}
[data-testid="stHeading"] h2 {{ font-size: 1.4rem !important; }}
[data-testid="stHeading"] h3 {{ font-size: 1.1rem !important; }}
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
.stApp {{ background: {PAGE_BG}; }}

.masthead {{ border-bottom: 2px solid currentColor; padding-bottom: 10px; margin-bottom: 18px; }}
.masthead .t {{ font-size: 1.7rem; font-weight: 700; letter-spacing: -0.02em; }}
.masthead .s {{ opacity: 0.7; font-size: 0.95rem; margin-top: 2px; }}

.ledger {{ display: flex; flex-wrap: wrap; border-top: 1px solid currentColor; border-bottom: 1px solid currentColor; margin: 14px 0 22px; }}
.ledger .cell {{ flex: 1 1 150px; padding: 12px 18px; border-left: 1px solid {RULE}; }}
.ledger .cell:first-child {{ flex: 2 1 260px; border-left: none; }}
.ledger .k {{ opacity: 0.7; font-size: 0.82rem; }}
.ledger .v {{ color: {INK}; font-size: 1.5rem; font-weight: 600; font-variant-numeric: tabular-nums; line-height: 1.25; }}
.ledger .cell:first-child .v {{ font-size: 2rem; font-weight: 700; letter-spacing: -0.02em; }}
.ledger .n {{ opacity: 0.7; font-size: 0.82rem; }}

.who {{ display: flex; flex-wrap: wrap; gap: 4px 28px; align-items: baseline; margin-bottom: 4px; }}
.who .name {{ font-size: 1.1rem; font-weight: 600; color: {INK}; }}
.who .f {{ color: rgba(128,128,128,1); font-size: 0.9rem; }}
.who .f b {{ font-weight: 500; color: inherit; }}

.tag {{ display: inline-block; font-size: 0.85rem; padding: 2px 9px; margin: 3px 5px 3px 0; border-radius: 2px; background: transparent; }}
.tag.have {{ border: 1px solid {GREEN}; color: {GREEN}; }}
.tag.miss {{ border: 1px dashed {BRICK}; color: {BRICK}; }}
.tag.other {{ border: 1px solid {RULE};  }}

.meter {{ margin: 10px 0 14px; color: {INK}; }}
.meter .row {{ display: flex; justify-content: space-between; font-size: 0.92rem; }}
.meter .row span:last-child {{ font-variant-numeric: tabular-nums; opacity: 0.7; }}
.meter .bar {{ height: 6px; background: {RULE}; margin-top: 4px; }}
.meter .bar i {{ display: block; height: 100%; background: {GREEN}; }}

.sec {{ color: {INK}; display: flex; justify-content: space-between; border-bottom: 1px solid {RULE}; padding: 4px 0; font-size: 0.92rem; }}
.sec .yes {{ color: {GREEN}; font-weight: 600; }}
.sec .no {{ color: {BRICK}; font-weight: 600; }}
.tip {{ color: {INK}; border-left: 3px solid {AMBER}; padding: 4px 0 4px 12px; margin: 8px 0; font-size: 0.92rem; }}
.note {{ opacity: 0.7; font-size: 0.88rem; }}

[data-testid="stSidebar"] {{ border-right: 1px solid {RULE}; }}
[data-testid="stTabs"] button {{ font-weight: 500; }}
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Cached loaders
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models (training them first if they are missing)...")
def load_models():
    """Load the vectorizer, label encoder and all six classifiers. Train if anything is missing."""
    metrics_path = os.path.join(MODEL_DIR, "model_metrics.json")
    names = list(train_model.build_models().keys())
    needed = [os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"), os.path.join(MODEL_DIR, "label_encoder.joblib"), metrics_path]
    needed += [os.path.join(MODEL_DIR, f"model_{train_model.model_slug(n)}.joblib") for n in names]
    if any(not os.path.exists(p) for p in needed):
        train_model.train(verbose=False)

    vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
    models = {n: joblib.load(os.path.join(MODEL_DIR, f"model_{train_model.model_slug(n)}.joblib")) for n in names}
    with open(metrics_path) as f:
        metrics = json.load(f)
    return models, vectorizer, label_encoder, metrics


@st.cache_data
def load_job_taxonomy():
    return pd.read_csv(JOB_DESC_FILE) if os.path.exists(JOB_DESC_FILE) else pd.DataFrame()


def adzuna_keys():
    """Keys typed into the sidebar this session, else None. Keys in secrets.toml or environment
    variables are found by live_jobs itself, so the sidebar stays optional."""
    app_id = st.session_state.get("adzuna_id", "").strip()
    app_key = st.session_state.get("adzuna_key", "").strip()
    return (app_id, app_key) if app_id and app_key else None


@st.cache_resource
def load_placement_bot():
    if not os.path.exists(PLACEMENT_KB):
        return None
    # The lambda runs at question time, so it always sees the keys currently in the sidebar.
    return chatbot_engine.PlacementChatbot(
        PLACEMENT_KB, live_search=lambda q: live_jobs.search_jobs(q, creds=adzuna_keys()))


def extract_text_from_upload(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        parts = []
        try:
            with pdfplumber.open(io.BytesIO(uploaded_file.getvalue())) as pdf:
                for page in pdf.pages:
                    txt = page.extract_text()
                    if txt:
                        parts.append(txt)
            return "\n".join(parts).strip()
        except Exception as e:
            st.error(f"Could not read this PDF: {e}")
            return ""
    if name.endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8", errors="ignore").strip()
    return ""


def style_fig(fig, height=340):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Public Sans, sans-serif", size=13),
        margin=dict(l=10, r=20, t=30, b=20), showlegend=False,
    )
    fig.update_xaxes(gridcolor=RULE, zerolinecolor=RULE)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def meter(label, value, maximum):
    pct = 0 if not maximum else max(0, min(100, value / maximum * 100))
    st.markdown(
        f'<div class="meter"><div class="row"><span>{label}</span><span>{value} / {maximum}</span></div>'
        f'<div class="bar"><i style="width:{pct:.0f}%"></i></div></div>',
        unsafe_allow_html=True,
    )


def callout(text, kind="tip"):
    st.markdown(f'<div class="tip">{text}</div>', unsafe_allow_html=True)


def tags(items, kind, prefix=""):
    return "".join(f'<span class="tag {kind}">{prefix}{s}</span>' for s in items)


models, vectorizer, label_encoder, model_metrics = load_models()
taxonomy_df = load_job_taxonomy()
all_categories = list(label_encoder.classes_)
model_names = list(models.keys())

SAMPLE_LABELS = {
    "sample_data_scientist.txt": "Data scientist",
    "sample_web_developer.txt": "Full stack web developer",
    "sample_devops_engineer.txt": "DevOps engineer",
    "sample_android_developer.txt": "Android developer",
    "sample_hr_recruiter.txt": "HR recruiter",
    "sample_staff_nurse.txt": "Staff nurse",
    "sample_pharmacist.txt": "Clinical pharmacist",
    "sample_electrical_engineer.txt": "Electrical engineer",
    "sample_electronics_engineer.txt": "Embedded / electronics engineer",
}
sample_options = {"None (upload or paste)": None}
for fname, label in SAMPLE_LABELS.items():
    if os.path.exists(os.path.join(SAMPLE_DIR, fname)):
        sample_options[label] = fname

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Settings")
    active_model_name = st.selectbox(
        "Classifier",
        model_names,
        index=model_names.index(DEFAULT_MODEL),
        help="All six models are trained on the same data. Compare them in the Models tab.",
    )
    st.caption(f"{len(all_categories)} job categories, {model_metrics.get('vocab_size', 0):,} text features.")

    chosen_sample = st.selectbox("Sample resume", list(sample_options.keys()))
    target_role_choice = st.selectbox(
        "Role to check the resume against",
        ["Same as predicted role"] + all_categories,
    )
    top_n_roles = st.slider("Roles shown in the chart", 2, 8, 4)
    min_confidence = st.slider("Hide roles below this confidence", 0.01, 0.50, 0.05, 0.01)

live_jobs.set_credentials(jooble_key=st.session_state.get("jooble_key", ""))
with st.sidebar:
    _found, _src = live_jobs.adzuna_credentials_with_source(adzuna_keys())
    with st.expander("Job search keys", expanded=not _found):
        st.text_input("App ID", key="adzuna_id", placeholder="ADZUNA_APP_ID")
        st.text_input("App key", key="adzuna_key", type="password", placeholder="ADZUNA_APP_KEY")
        st.text_input("Jooble key (optional second source)", key="jooble_key", type="password", placeholder="JOOBLE_API_KEY")
        if _found:
            st.caption(f"Adzuna keys loaded from {_src}.")
        else:
            st.caption("No keys found. Paste them above, or put them in .streamlit/secrets.toml next to app.py. "
                       "Free keys: developer.adzuna.com.")
        if st.button("Test Adzuna connection", **STRETCH):
            _ok, _msg = live_jobs.check_adzuna(adzuna_keys(), st.session_state.get("live_country_code", "in"))
            (st.success if _ok else st.error)(_msg)

classifier = models[active_model_name]
xai_model = models["Logistic Regression"]  # linear, so each keyword's weight can be read directly

st.markdown(
    '<div class="masthead"><div class="t">Resume classifier</div>'
    '<div class="s">Sort resumes into 20 job categories, check them against a role, and get placement guidance.</div></div>',
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_roles, tab_models, tab_live, tab_chat = st.tabs(
    ["Resume analysis", "Batch screening", "Roles and skills", "Models", "Live openings", "Placement chatbot"]
)

# =============================================================================
# Resume analysis
# =============================================================================
with tab_single:
    sample_text = ""
    if sample_options.get(chosen_sample):
        with open(os.path.join(SAMPLE_DIR, sample_options[chosen_sample]), "r", encoding="utf-8") as f:
            sample_text = f.read()

    input_mode = st.radio("Resume source", ["Upload a file", "Paste text"], horizontal=True)
    resume_text, source_name = "", "pasted text"

    if input_mode == "Upload a file":
        uploaded_file = st.file_uploader("PDF or TXT file", type=["pdf", "txt"])
        if uploaded_file is not None:
            source_name = uploaded_file.name
            resume_text = extract_text_from_upload(uploaded_file)
        elif sample_text:
            callout(f"Showing the sample resume: {chosen_sample}. Upload a file to use your own.")
            resume_text, source_name = sample_text, sample_options[chosen_sample]
    else:
        resume_text = st.text_area(
            "Resume text", value=sample_text, height=240,
            placeholder="Paste the full resume: summary, skills, experience, education.",
        ).strip()

    if not resume_text:
        callout("Upload a resume, paste its text, or pick a sample resume in the sidebar.")
    else:
        cleaned = nlp_engine.clean_text_for_nlp(resume_text)
        if len(cleaned) < 35:
            callout("Very little text was extracted. If this is a scanned PDF, upload a text-based PDF or paste the text.")
        else:
            top_predictions = nlp_engine.predict_categories(classifier, vectorizer, label_encoder, cleaned, top_n=top_n_roles)
            all_probs = nlp_engine.get_all_category_probabilities(classifier, vectorizer, label_encoder, cleaned)
            best_category, best_score = top_predictions[0]

            if st.session_state.get("resume_role") != best_category:
                st.session_state["live_role"] = best_category  # Live openings follows the new resume
            st.session_state["resume_role"] = best_category
            active_target = best_category if target_role_choice == "Same as predicted role" else target_role_choice

            contact = nlp_engine.extract_contact_info(resume_text)
            skills_data = nlp_engine.extract_skills(resume_text, target_category=active_target)
            st.session_state["resume_matched_skills"] = skills_data.get("matched_target_skills", [])
            st.session_state["resume_missing_skills"] = skills_data.get("missing_target_skills", [])
            ats = nlp_engine.calculate_ats_score(resume_text, active_target, best_score, skills_data)
            xai = nlp_engine.explain_prediction(xai_model, vectorizer, label_encoder, cleaned, best_category, top_k=8)

            exp = contact.get("estimated_experience_years")
            st.markdown(
                f'<div class="who"><span class="name">{contact.get("name") or "Name not found"}</span>'
                f'<span class="f">Email <b>{contact.get("email") or "not found"}</b></span>'
                f'<span class="f">Phone <b>{contact.get("phone") or "not found"}</b></span>'
                f'<span class="f">Experience <b>{f"{exp} years" if exp else "not stated"}</b></span>'
                f'<span class="f">Source <b>{source_name}</b></span></div>',
                unsafe_allow_html=True,
            )

            n_found = len(skills_data["all_found_skills"])
            st.markdown(
                f"""
<div class="ledger">
  <div class="cell"><div class="k">Closest category</div><div class="v">{best_category}</div>
    <div class="n">{best_score:.0%} confidence, {active_model_name}</div></div>
  <div class="cell"><div class="k">ATS score for {active_target}</div><div class="v">{ats['total_score']} / 100</div></div>
  <div class="cell"><div class="k">Skills found</div><div class="v">{n_found}</div>
    <div class="n">{len(skills_data['matched_target_skills'])} match {active_target}</div></div>
</div>""",
                unsafe_allow_html=True,
            )

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Category confidence")
                shown = [p for p in top_predictions if p[1] >= min_confidence]
                if len(shown) < 3:  # always show at least three so the chart can be compared
                    shown = top_predictions[:3]
                df_p = pd.DataFrame(shown, columns=["Category", "Probability"])
                fig = px.bar(df_p, x="Probability", y="Category", orientation="h", text=df_p["Probability"].map("{:.1%}".format))
                fig.update_traces(marker_color=GREEN, textposition="outside")
                fig.update_yaxes(autorange="reversed", title="")
                fig.update_xaxes(title="", tickformat=".0%", range=[0, min(1.0, df_p["Probability"].max() * 1.22)])
                st.plotly_chart(style_fig(fig), **STRETCH)
            with c2:
                st.subheader("All categories")
                cats = list(all_probs.keys())
                vals = [all_probs[c] for c in cats]
                radar = go.Figure(go.Scatterpolar(
                    r=vals + vals[:1], theta=cats + cats[:1], fill="toself",
                    fillcolor=GREEN_FILL, line=dict(color=GREEN, width=2),
                ))
                radar.update_layout(polar=dict(
                    radialaxis=dict(visible=True, range=[0, max(max(vals) * 1.15, 0.2)], gridcolor=RULE, showticklabels=False),
                    angularaxis=dict(tickfont=dict(size=9), gridcolor=RULE),
                    bgcolor="rgba(0,0,0,0)"))
                radar.update_layout(margin=dict(l=95, r=95, t=20, b=20))
                st.plotly_chart(style_fig(radar, 380).update_layout(margin=dict(l=95, r=95, t=20, b=20)), **STRETCH)

            with st.expander("Prediction from each of the six models"):
                rows = []
                for name, mdl in models.items():
                    pr = nlp_engine.predict_categories(mdl, vectorizer, label_encoder, cleaned, top_n=1)[0]
                    rows.append({"Model": name, "Predicts": pr[0], "Confidence": f"{pr[1]:.1%}"})
                df_votes = pd.DataFrame(rows)
                st.dataframe(df_votes, **STRETCH, hide_index=True)
                agree = (df_votes["Predicts"] == best_category).sum()
                st.caption(f"{agree} of {len(df_votes)} models agree with {best_category}. "
                           "When the models disagree, treat the result as uncertain.")

            st.divider()
            g1, g2 = st.columns([1.1, 0.9])
            with g1:
                st.subheader(f"Skills for {active_target}")
                st.markdown("**Found in the resume**")
                if skills_data["matched_target_skills"]:
                    st.markdown(tags([s.title() for s in skills_data["matched_target_skills"]], "have"), unsafe_allow_html=True)
                else:
                    st.markdown('<span class="note">No skills from this role\'s list were found.</span>', unsafe_allow_html=True)
                st.markdown("**Worth adding**")
                missing = skills_data["missing_target_skills"][:10]
                if missing:
                    st.markdown(tags([s.title() for s in missing], "miss", "+ "), unsafe_allow_html=True)
                    st.caption("Add these only if you actually have the skill.")
                else:
                    st.success("The resume covers every skill on this role's list.")

                other = []
                for oc in [c for c in skills_data["found_by_category"] if c != active_target][:3]:
                    other.extend(skills_data["found_by_category"][oc][:3])
                extras = [s for s in skills_data.get("soft_skills", [])] + sorted(set(other))
                if extras:
                    st.markdown("**Other skills detected**")
                    st.markdown(tags([s.title() if s.islower() else s for s in extras], "other"), unsafe_allow_html=True)

            with g2:
                st.subheader("ATS audit")
                meter("Role relevance", ats["domain_score"], 30)
                meter("Skill keywords", ats["skills_score"], 30)
                meter("Sections present", ats["section_score"], 25)
                meter("Contact details", ats["contact_score"], 15)
                for sec_name, present in ats["sections"].items():
                    mark = '<span class="yes">Present</span>' if present else '<span class="no">Missing</span>'
                    st.markdown(f'<div class="sec"><span>{sec_name}</span>{mark}</div>', unsafe_allow_html=True)
                if ats["recommendations"]:
                    st.markdown("**To improve**")
                    for rec in ats["recommendations"]:
                        st.markdown(f'<div class="tip">{rec}</div>', unsafe_allow_html=True)

            st.divider()
            st.subheader(f"Words that pushed the result toward {best_category}")
            st.caption("Weights come from the Logistic Regression model, whichever classifier is selected, because its weights can be read directly.")
            if xai:
                df_x = pd.DataFrame(xai, columns=["Keyword", "Weight"]).sort_values("Weight")
                fx = px.bar(df_x, x="Weight", y="Keyword", orientation="h")
                fx.update_traces(marker_color=GREEN)
                fx.update_xaxes(title="")
                fx.update_yaxes(title="")
                st.plotly_chart(style_fig(fx, 300), **STRETCH)
            else:
                st.write("No keyword weights available for this resume.")

            with st.expander("Extracted text and statistics"):
                s1, s2, s3 = st.columns(3)
                s1.metric("Characters", f"{len(resume_text):,}")
                s2.metric("Words", f"{len(resume_text.split()):,}")
                s3.metric("Distinct tokens", f"{len(set(cleaned.split())):,}")
                st.text_area("Extracted text", value=resume_text, height=220)

# =============================================================================
# Batch screening
# =============================================================================
with tab_batch:
    st.header("Batch screening")
    st.write("Upload several resumes to rank them against one open role.")

    col_t, col_u = st.columns([1, 2])
    with col_t:
        hr_target_role = st.selectbox("Open role", all_categories, key="hr_target_role")
        min_fit = st.slider("Minimum ATS score to list", 0, 100, 40)
    with col_u:
        batch_files = st.file_uploader("Resumes (PDF or TXT)", type=["pdf", "txt"], accept_multiple_files=True, key="batch_uploader")

    use_demo = st.checkbox("Use the bundled sample resumes instead", value=False)
    records = []
    if use_demo and os.path.exists(SAMPLE_DIR):
        for sf in sorted(os.listdir(SAMPLE_DIR)):
            if sf.endswith(".txt"):
                with open(os.path.join(SAMPLE_DIR, sf), "r", encoding="utf-8") as f:
                    records.append({"filename": sf, "text": f.read()})
    for bf in batch_files or []:
        txt = extract_text_from_upload(bf)
        if txt:
            records.append({"filename": bf.name, "text": txt})

    if not records:
        callout("Add resumes above, or tick the box to use the bundled samples.")
    else:
        results = []
        with st.spinner(f"Scoring {len(records)} resumes..."):
            for rec in records:
                cl = nlp_engine.clean_text_for_nlp(rec["text"])
                contact = nlp_engine.extract_contact_info(rec["text"])
                primary, conf = nlp_engine.predict_categories(classifier, vectorizer, label_encoder, cl, top_n=2)[0]
                sk = nlp_engine.extract_skills(rec["text"], target_category=hr_target_role)
                ats_r = nlp_engine.calculate_ats_score(rec["text"], hr_target_role, conf, sk)
                if primary == hr_target_role and ats_r["total_score"] >= 75:
                    status = "Strong fit"
                elif primary == hr_target_role or ats_r["total_score"] >= 60:
                    status = "Moderate fit"
                else:
                    status = "Possible mismatch"
                results.append({
                    "Candidate": contact.get("name") or "Name not found",
                    "File": rec["filename"],
                    "Predicted category": primary,
                    "Confidence": f"{conf:.0%}",
                    "ATS score": ats_r["total_score"],
                    "Skills matched": len(sk["matched_target_skills"]),
                    "Fit": status,
                    "Email": contact.get("email") or "n/a",
                })
        df_b = pd.DataFrame(results).sort_values("ATS score", ascending=False).reset_index(drop=True)
        shown_b = df_b[df_b["ATS score"] >= min_fit]
        st.subheader(f"Ranking for {hr_target_role}")
        st.dataframe(
            shown_b, **STRETCH, hide_index=True,
            column_config={"ATS score": st.column_config.ProgressColumn("ATS score", min_value=0, max_value=100, format="%d")},
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Resumes scored", len(df_b))
        m2.metric("Strong fits", int((df_b["Fit"] == "Strong fit").sum()))
        m3.metric("Average ATS score", f"{df_b['ATS score'].mean():.1f}")
        buf = io.StringIO()
        df_b.to_csv(buf, index=False)
        st.download_button("Download full ranking (CSV)", buf.getvalue(),
                           file_name=f"screening_{hr_target_role.replace(' ', '_').lower()}.csv", mime="text/csv")

# =============================================================================
# Roles and skills
# =============================================================================
with tab_roles:
    st.header("Roles and skills")
    st.caption(f"The {len(all_categories)} categories the classifier knows, with the skills used for gap analysis.")
    selected_cat = st.selectbox("Role", all_categories)

    if not taxonomy_df.empty and selected_cat in taxonomy_df["category"].values:
        info = taxonomy_df[taxonomy_df["category"] == selected_cat].iloc[0]
        skills_list = [s.strip() for s in str(info.get("required_skills", "")).split(",") if s.strip()]
        r1, r2 = st.columns([1.2, 0.8])
        with r1:
            st.subheader(selected_cat)
            st.markdown("**Keywords that define this role**")
            st.write(info.get("description", ""))
            st.markdown("**Skills the gap analysis looks for**")
            st.markdown(tags(skills_list, "have"), unsafe_allow_html=True)
        with r2:
            st.subheader("Skills listed per role")
            counts = pd.DataFrame([
                {"Role": row["category"], "Skills": len([s for s in str(row.get("required_skills", "")).split(",") if s.strip()])}
                for _, row in taxonomy_df.iterrows()
            ])
            ft = px.bar(counts, x="Skills", y="Role", orientation="h")
            ft.update_traces(marker_color=[GREEN if r == selected_cat else GREEN_SOFT for r in counts["Role"]])
            ft.update_yaxes(autorange="reversed", title="")
            ft.update_xaxes(title="")
            st.plotly_chart(style_fig(ft, 560), **STRETCH)

# =============================================================================
# Models
# =============================================================================
with tab_models:
    st.header("Models")
    per_model = model_metrics.get("models", {})
    st.write(
        f"Six classifiers were trained on the same {model_metrics.get('train_size', '?')} resumes and tested on "
        f"{model_metrics.get('test_size', '?')} unseen ones."
    )
    st.markdown(
        '<div class="tip">The training resumes are generated from templates. On full-length resumes every model scores '
        'close to 100%, which says the data is easy, not that the models are equally good on real resumes. '
        f'The stress test keeps only {model_metrics.get("stress_keep_fraction", 0.03):.0%} of the words in each test resume, '
        'which is where the models actually differ. Retrain on real resumes before relying on any figure here.</div>',
        unsafe_allow_html=True,
    )

    if per_model:
        rows = []
        for name, m in per_model.items():
            rows.append({
                "Model": name,
                "Test accuracy": m["accuracy"],
                "Macro F1": m["macro_f1"],
                f"CV macro F1 ({model_metrics.get('cv_folds', 3)}-fold)": f"{m['cv_macro_f1_mean']:.3f} +/- {m['cv_macro_f1_std']:.3f}",
                "Stress-test accuracy": m["stress_accuracy"],
                "Training time (s)": m["train_seconds"],
                "Predict (ms/resume)": m["predict_ms_per_resume"],
            })
        df_m = pd.DataFrame(rows)
        st.dataframe(
            df_m, **STRETCH, hide_index=True,
            column_config={
                "Test accuracy": st.column_config.NumberColumn(format="%.3f"),
                "Macro F1": st.column_config.NumberColumn(format="%.3f"),
                "Stress-test accuracy": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        best = model_metrics.get("best_model_by_cv")
        if best:
            st.caption(f"Best on cross-validation, with ties broken by the stress test: {best}.")

        fs = px.bar(df_m, x="Model", y="Stress-test accuracy")
        fs.update_traces(marker_color=[GREEN if n == active_model_name else GREEN_SOFT for n in df_m["Model"]],
                         text=df_m["Stress-test accuracy"].map("{:.2f}".format), textposition="outside")
        fs.update_yaxes(range=[0, 1.1], title="Accuracy on truncated resumes")
        fs.update_xaxes(title="")
        st.plotly_chart(style_fig(fs, 320), **STRETCH)

        st.subheader(f"Detail: {active_model_name}")
        pm = per_model[active_model_name]
        classes = model_metrics.get("classes", all_categories)
        cm = pm["confusion_matrix"]
        if cm and len(cm) == len(classes):
            fcm = px.imshow(cm, x=classes, y=classes, text_auto=True,
                            color_continuous_scale=[[0, SURFACE], [1, GREEN]],
                            labels=dict(x="Predicted", y="Actual", color="Resumes"))
            fcm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fcm, 640), **STRETCH)
        rep = pm["classification_report"]
        st.dataframe(pd.DataFrame([
            {"Category": c, "Precision": rep[c]["precision"], "Recall": rep[c]["recall"],
             "F1": rep[c]["f1-score"], "Test resumes": int(rep[c]["support"])}
            for c in classes if c in rep
        ]), **STRETCH, hide_index=True,
            column_config={k: st.column_config.NumberColumn(format="%.2f") for k in ["Precision", "Recall", "F1"]})

    st.markdown(
        "**How it works.** Text is lower-cased and cleaned while keeping tokens such as C++, C# and CI/CD. "
        "TF-IDF with unigrams and bigrams turns each resume into a vector. The six classifiers are Logistic Regression, "
        "Linear SVM (with calibrated probabilities), Multinomial Naive Bayes, Random Forest, K-Nearest Neighbors and Gradient Boosting."
    )

# =============================================================================
# Live openings
# =============================================================================
with tab_live:
    st.header("Live openings")
    st.write("Listings are requested when you press the button, so they are current, not stored in this project.")

    default_role = st.session_state.get("resume_role")
    st.session_state.setdefault("live_role", default_role if default_role in all_categories else all_categories[0])
    country_names = {code: v[0] for code, v in live_jobs.COUNTRIES.items()}
    OTHER = "Other country (links only)"
    l1, l2, l3 = st.columns([2, 2, 2])
    with l1:
        live_role = st.selectbox("Role", all_categories, key="live_role")
    with l2:
        country_label = st.selectbox("Country", list(country_names.values()) + [OTHER], index=0,
                                     help="Adzuna keeps a separate job index for each of these countries.")
    with l3:
        live_location = st.text_input("City (optional)", value="", help="For example Bengaluru, London or Toronto. Leave blank for the whole country.")
    if country_label == OTHER:
        other_country = st.text_input("Country name", placeholder="For example United Arab Emirates")
        live_country, country_text = "other", (other_country.strip() or "")
    else:
        live_country = next(c for c, n in country_names.items() if n == country_label)
        country_text = country_label
    place_text = live_location.strip() or country_text
    st.session_state["live_country_code"] = live_country if live_country in live_jobs.COUNTRIES else "in"
    go_live = st.button("Search now", type="primary")

    if go_live:
        with st.spinner("Contacting job sources..."):
            st.session_state["live_result"] = live_jobs.search_jobs(
                live_role, live_location.strip() or country_text, limit=20, force_refresh=True,
                creds=adzuna_keys(), country=live_country)
            st.session_state["live_role_shown"] = live_role

    res = st.session_state.get("live_result")
    shown_role = st.session_state.get("live_role_shown", live_role)
    if res is None:
        callout("Choose a role and press Search now.")
    else:
        if res.jobs:
            st.caption(f"{len(res.jobs)} listings for {shown_role}, fetched {res.fetched_at:%d %b %Y, %H:%M} from {', '.join(res.sources_used)}.")
            df_l = pd.DataFrame([{"Title": j.title, "Company": j.company, "Location": j.location, "Posted": j.posted,
                                  "Pay": j.salary, "Source": j.source, "Link": j.url} for j in res.jobs])
            st.dataframe(df_l, **STRETCH, hide_index=True,
                         column_config={"Link": st.column_config.LinkColumn("Link", display_text="Open")})
        else:
            callout("No listings could be loaded. " + ("; ".join(res.errors) if res.errors else "The source returned nothing for this search."))
        if res.irrelevant_dropped:
            st.caption(f"{res.irrelevant_dropped} unrelated postings from the source were discarded.")
        if not res.any_key_configured:
            st.markdown(
                '<div class="tip">No job-search keys are set. Without a key only remote tech and marketing jobs can be '
                'listed, and nothing for nursing, pharmacy, engineering or other streams. Paste your Adzuna App ID and key '
                '(or a Jooble key) in the sidebar under <b>Job search keys</b>, then search again.</div>',
                unsafe_allow_html=True,
            )

    with st.expander("Check every stream at once (uses one Adzuna call per role)"):
        st.caption("Looks up current openings for all 20 job categories in the job description list, for the country and city above. "
                   "Results are cached for 15 minutes, so repeating this does not use more of your monthly limit.")
        if st.button("Check all 20 streams"):
            rows, prog = [], st.progress(0.0)
            for i, role in enumerate(all_categories):
                r = live_jobs.search_jobs(role, live_location.strip() or country_text, limit=50, creds=adzuna_keys(), country=live_country)
                top = r.jobs[0] if r.jobs else None
                if top:
                    newest = f"{top.title} at {top.company}"
                elif not r.any_key_configured:
                    newest = "needs an Adzuna key"
                elif r.errors:
                    newest = "request failed: " + r.errors[0][:80]
                else:
                    newest = "no matching postings in the last 90 days"
                bl = live_jobs.board_links(role, live_location.strip() or country_text, live_country)
                rows.append({"Stream": role, "Current openings": len(r.jobs), "Newest posting": newest,
                             "Posted": top.posted if top else "", "Link": top.url if top else "",
                             "Naukri": bl.get("Naukri", ""), "LinkedIn": bl["LinkedIn"], "Indeed": bl["Indeed"]})
                prog.progress((i + 1) / len(all_categories))
            prog.empty()
            st.session_state["stream_overview"] = pd.DataFrame(rows)
            st.session_state["stream_overview_time"] = pd.Timestamp.now()
        ov = st.session_state.get("stream_overview")
        if ov is not None:
            st.caption(f"Checked {st.session_state['stream_overview_time']:%d %b %Y, %H:%M}. "
                       "Openings are counted among the 50 most recent matching postings.")
            st.dataframe(ov, hide_index=True, **STRETCH,
                         column_config={"Link": st.column_config.LinkColumn("Link", display_text="Open"),
                                        "Naukri": st.column_config.LinkColumn("Naukri", display_text="Search"),
                                        "LinkedIn": st.column_config.LinkColumn("LinkedIn", display_text="Search"),
                                        "Indeed": st.column_config.LinkColumn("Indeed", display_text="Search")})

    st.subheader("Search on the job boards")
    links = live_jobs.board_links(live_role, live_location.strip() or country_text, live_country)
    st.markdown("  |  ".join(f"[{name}]({url})" for name, url in links.items()))
    st.caption("These open each site's own search for this role, filtered to recent postings for freshers.")

# =============================================================================
# Placement chatbot
# =============================================================================
with tab_chat:
    st.header("Placement chatbot")
    st.caption("Ask about placement drives, companies, eligibility, interview preparation, or current openings for a role.")

    bot = load_placement_bot()
    if bot is None:
        st.error(f"Placement data not found. Put placement_data.json in {os.path.join(_APP_DIR, 'data')} or next to app.py.")
    else:
        if "chat_state" not in st.session_state:
            st.session_state["chat_state"] = bot.new_state()
            st.session_state["chat_history"] = []
        chat_state = st.session_state["chat_state"]
        chat_state["resume_role"] = st.session_state.get("resume_role")
        chat_state["resume_matched_skills"] = st.session_state.get("resume_matched_skills", [])
        chat_state["resume_missing_skills"] = st.session_state.get("resume_missing_skills", [])

        cs1, cs2 = st.columns([3, 1])
        with cs1:
            if chat_state["resume_role"]:
                st.write(f"Answers are tailored to your resume role: **{chat_state['resume_role']}**.")
            else:
                st.write("Analyse a resume first and the answers will be tailored to its predicted role.")
            if chat_state["profile"]:
                st.caption("Remembered: " + ", ".join(f"{k} {v}" for k, v in chat_state["profile"].items()))
            age_note = bot._drives_age_note()
            if age_note:
                st.caption(age_note)
        with cs2:
            if st.button("Clear chat", **STRETCH):
                st.session_state["chat_state"] = bot.new_state()
                st.session_state["chat_history"] = []
                st.rerun()

        typed = st.chat_input("For example: Current openings for staff nurse, or Am I eligible for Apollo? 70%, no backlogs")
        if typed:
            reply = bot.respond(typed, chat_state)
            st.session_state["chat_history"].append({"role": "user", "content": typed})
            st.session_state["chat_history"].append({"role": "assistant", "content": reply["text"]})

        history = st.session_state["chat_history"]
        if not history:
            history.append({"role": "assistant", "content": bot.respond("hi", chat_state)["text"]})
        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
