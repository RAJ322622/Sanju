#!/usr/bin/env python3
"""
Streamlit web application for Fake Job Post Detection System.
Provides an interactive interface for users to analyze job postings.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import yaml
from pathlib import Path
import sys
import os
import re
import hmac
import hashlib
import secrets

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models.predict import JobPostPredictor, create_sample_job_posting, create_fake_job_posting
from models.train import ModelTrainer
from data.preprocess import DataPreprocessor

# Page configuration
st.set_page_config(
    page_title="Fake Job Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# JobSafe-inspired dark navy / purple theme
st.markdown("""
<style>
:root{color-scheme:dark}
html,body,[data-testid="stAppViewContainer"]{background:#080e2b;color:#f7f5ff}
[data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 100% 0%,rgba(111,38,225,.28),transparent 34%),radial-gradient(ellipse at 0% 100%,rgba(84,25,190,.20),transparent 35%),linear-gradient(112deg,#080e2b,#11143a 52%,#080e29)}
[data-testid="stHeader"]{background:rgba(8,13,39,.92)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#111333 0%,#171044 75%,#24105a 100%);border-right:1px solid rgba(151,103,255,.25)}
[data-testid="stSidebar"] *{color:#f4f1ff}
.block-container{padding-top:1.2rem;padding-bottom:2.5rem;max-width:1600px}
h1,h2,h3,h4{color:#faf8ff!important;letter-spacing:-.025em}
p,label,.stMarkdown,[data-testid="stCaptionContainer"]{color:#d2cfea}
[data-testid="stMetric"]{background:linear-gradient(135deg,rgba(99,49,170,.30),rgba(26,35,83,.88));border:1px solid rgba(151,105,255,.28);border-radius:17px;padding:16px 18px;box-shadow:0 8px 25px rgba(0,0,0,.16)}
[data-testid="stMetricLabel"]{color:#d9d2f4!important}[data-testid="stMetricValue"]{color:#fff!important}
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"] button{border:0;border-radius:12px;color:white;font-weight:750;background:linear-gradient(100deg,#9845ff,#702de2);box-shadow:0 7px 22px rgba(116,43,229,.25);min-height:2.7rem}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stFormSubmitButton"] button:hover{color:white;border:1px solid #c49aff;filter:brightness(1.08)}
.stTextInput input,.stTextArea textarea,.stSelectbox div[data-baseweb="select"],.stNumberInput input{background:rgba(92,91,143,.2)!important;color:#fff!important;border:1px solid rgba(163,143,225,.38)!important;border-radius:11px!important}
.stTextInput input::placeholder,.stTextArea textarea::placeholder{color:#c5bfdc!important}
[data-testid="stFileUploader"]{background:rgba(76,67,130,.16);border:1px dashed rgba(164,124,255,.5);border-radius:14px}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid rgba(143,115,221,.25);border-radius:12px;overflow:hidden}
[data-testid="stExpander"]{border:1px solid rgba(151,112,235,.28);border-radius:12px;background:rgba(35,34,78,.4)}
hr{border-color:rgba(155,125,230,.22)}
/* Authentication and dashboard surfaces */
.auth-shell{background:linear-gradient(145deg,rgba(31,30,75,.90),rgba(14,17,51,.96));border:1px solid rgba(133,65,255,.78);border-radius:25px;padding:26px 30px;box-shadow:0 20px 65px rgba(0,0,0,.32),inset 0 0 30px rgba(121,59,231,.08)}
.brand-title{font-size:2.2rem;font-weight:850;color:#fff;letter-spacing:-.045em}.brand-title span{color:#a34cff}
.hero-title{font-size:clamp(2.2rem,4vw,3.65rem);line-height:1.08;font-weight:850;color:white;letter-spacing:-.045em}.hero-title span{color:#a34cff}
.small-muted{color:#bdb8d5;font-size:.94rem}
.feature-chip{background:rgba(112,67,194,.20);border:1px solid rgba(166,119,255,.18);padding:12px 15px;border-radius:14px;margin:10px 0;color:#f4efff;font-weight:650}
.auth-shell [data-testid="stRadio"]>div{display:flex;gap:4px;background:rgba(107,105,160,.22);padding:5px;border-radius:15px}
.auth-shell [data-testid="stRadio"] label{flex:1;justify-content:center;background:transparent;border-radius:12px;padding:12px 8px;font-weight:750}
.auth-shell [data-testid="stRadio"] label:has(input:checked){background:linear-gradient(105deg,#963eff,#7c2ff2);box-shadow:0 8px 24px rgba(126,46,243,.28)}
.auth-shell [data-testid="stRadio"] label p{font-size:1.05rem;color:#fff}
.auth-shell [data-testid="stTextInput"] input{height:3.25rem;font-size:1rem}
.auth-shell [data-testid="stFormSubmitButton"] button{height:3.45rem;font-size:1.08rem}
.result-real{background:rgba(18,166,105,.16);border:1px solid rgba(40,220,143,.5);padding:18px;border-radius:15px}
.result-fake{background:rgba(206,45,83,.16);border:1px solid rgba(255,92,125,.5);padding:18px;border-radius:15px}
.section-card{background:linear-gradient(145deg,rgba(23,29,69,.94),rgba(13,20,51,.96));border:1px solid rgba(124,111,207,.25);border-radius:17px;padding:17px 19px}
.hero-panel{background:radial-gradient(ellipse at 72% 55%,rgba(111,42,245,.72),transparent 48%),linear-gradient(105deg,#5920b6,#27136e 55%,#3d1b9a);border:1px solid rgba(175,124,255,.45);border-radius:20px;padding:23px 26px}
.sidebar-brand{font-size:1.45rem;font-weight:850;letter-spacing:-.04em}.sidebar-brand span{color:#a34cff}
div[data-testid="stRadio"]>label{font-weight:650}
@media(max-width:900px){.auth-shell{padding:20px 18px}.brand-title{font-size:1.8rem}.hero-title{font-size:2.2rem}}

/* Auth layout: use a real Streamlit bordered container, not an HTML wrapper */
.auth-card-anchor [data-testid="stVerticalBlockBorderWrapper"]{background:linear-gradient(145deg,rgba(31,30,75,.94),rgba(14,17,51,.98));border:1px solid rgba(133,65,255,.78)!important;border-radius:26px!important;padding:25px 28px!important;box-shadow:0 20px 65px rgba(0,0,0,.32),inset 0 0 30px rgba(121,59,231,.08)}
.auth-card-anchor [data-testid="stVerticalBlockBorderWrapper"]>div{gap:.55rem}
.auth-card-anchor [data-testid="stRadio"]{margin:0 0 10px 0}
.auth-card-anchor [data-testid="stRadio"]>label{display:none}
.auth-card-anchor [data-testid="stRadio"] div[role="radiogroup"]{display:flex!important;gap:4px!important;background:rgba(107,105,160,.22)!important;padding:5px!important;border-radius:16px!important;width:100%}
.auth-card-anchor [data-testid="stRadio"] div[role="radiogroup"] label{flex:1!important;min-height:54px!important;display:flex!important;align-items:center!important;justify-content:center!important;border-radius:13px!important;padding:8px 10px!important;background:transparent!important;border:0!important;margin:0!important}
.auth-card-anchor [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked){background:linear-gradient(105deg,#963eff,#7c2ff2)!important;box-shadow:0 8px 24px rgba(126,46,243,.28)!important}
.auth-card-anchor [data-testid="stRadio"] div[role="radiogroup"] label p{color:#fff!important;font-size:1.05rem!important;font-weight:750!important;margin:0!important}
.auth-card-anchor [data-testid="stRadio"] div[role="radiogroup"] label input{accent-color:#a34cff}
.auth-card-anchor [data-testid="stTextInput"] input{height:3.35rem!important;font-size:1rem!important;background:rgba(111,108,159,.22)!important;border:1px solid rgba(157,139,224,.42)!important;border-radius:14px!important;color:#fff!important;padding-left:14px!important}
.auth-card-anchor [data-testid="stTextInput"] input::placeholder{color:#efecfa!important;opacity:1!important}
.auth-card-anchor [data-testid="stForm"]{border:0!important;padding:0!important}
.auth-card-anchor [data-testid="stFormSubmitButton"] button{height:3.55rem!important;font-size:1.08rem!important;border-radius:15px!important}
.auth-card-anchor [data-testid="stAlert"]{border-radius:12px!important}
@media(max-width:900px){.auth-card-anchor [data-testid="stVerticalBlockBorderWrapper"]{padding:20px 18px!important}}

</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Local JSON-file authentication
# User records are stored in users.json beside this app's project root.
# Passwords are stored as salted PBKDF2 hashes, never as plain text.
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
USERS_FILE = PROJECT_ROOT / "users.json"


def load_users():
    """Load registered users from users.json; create it when first needed."""
    if not USERS_FILE.exists():
        USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
        USERS_FILE.write_text("{}", encoding="utf-8")
        return {}
    try:
        with USERS_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_users(users):
    """Atomically save the user dictionary."""
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp_file = USERS_FILE.with_name(USERS_FILE.name + ".tmp")
    with temp_file.open("w", encoding="utf-8") as file:
        json.dump(users, file, indent=4, ensure_ascii=False)
    os.replace(temp_file, USERS_FILE)


def make_password_hash(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), 300_000
    ).hex()
    return salt, digest


def register_user(name, email, password):
    name = name.strip()
    email = email.strip().lower()
    if not name:
        return False, "Please enter your full name."
    if not re.fullmatch(r"[A-Za-z0-9._%+-]+@gmail\.com", email):
        return False, "Please enter a valid Gmail address ending in @gmail.com."
    if len(password) < 8:
        return False, "Password must contain at least 8 characters."
    users = load_users()
    if email in users:
        return False, "This Gmail address is already registered. Please log in."
    salt, password_hash = make_password_hash(password)
    users[email] = {
        "name": name,
        "email": email,
        "salt": salt,
        "password_hash": password_hash,
    }
    save_users(users)
    return True, "Account created successfully. Please log in with your Gmail and password."


def authenticate_user(email, password):
    email = email.strip().lower()
    users = load_users()
    account = users.get(email)
    if not account:
        return False, None
    salt = account.get("salt", "")
    saved_hash = account.get("password_hash", "")
    if not salt or not saved_hash:
        return False, None
    _, entered_hash = make_password_hash(password, salt)
    if hmac.compare_digest(entered_hash, saved_hash):
        return True, account.get("name", "User")
    return False, None


class FakeJobDetectionApp:
    """Main Streamlit application class."""
    
    def __init__(self):
        """Initialize the application."""
        self.predictor = None
        self.trainer = None
        self.config = self._load_config()
        
    def _load_config(self):
        """Load configuration file."""
        try:
            with open("config.yaml", 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            st.warning("Config file not found. Using default settings.")
            return {}
    
    def initialize_models(self):
        """Initialize models for prediction."""
        if self.predictor is None:
            try:
                self.predictor = JobPostPredictor()
                # Try to load all models
                self.predictor.load_all_models()
                return True
            except Exception as e:
                st.error(f"Error loading models: {e}")
                return False
        return True
    
    def main_page(self):
        """Render authentication and the complete application navigation."""
        if not st.session_state.get("jobsafe_authenticated", False):
            self.auth_page()
            return

        if not self.initialize_models():
            st.error("Unable to initialize the prediction models. Check the trained model files and setup instructions.")
            return

        self.sidebar()
        page = st.session_state.get("jobsafe_page", "Dashboard")
        user = st.session_state.get("jobsafe_user", "User")

        if page == "Dashboard":
            self.dashboard_page(user)
        elif page == "Check Job (Prediction)":
            self.analyze_job_posting()
        elif page == "My Predictions":
            self.prediction_history_page()
        elif page == "Analytics":
            self.model_performance()
        elif page == "Model Information":
            self.model_information_page()
        elif page == "Dataset":
            self.about_page()
        elif page == "Training":
            self.training_dashboard()
        elif page == "Batch Analysis":
            self.batch_analysis()
        elif page == "":
            st.header("")
            st.subheader("Prediction preferences")
            st.slider("Fake Probability Threshold", 0.0, 1.0, 0.35, 0.05, key="confidence_threshold")
            st.caption("A posting is flagged FAKE when its fake-class probability is at least this threshold.")
            st.subheader("Account")
            st.write(f"Signed in as **{user}**")
            if st.button("Log Out"):
                st.session_state.jobsafe_authenticated = False
                st.session_state.pop("jobsafe_user", None)
                st.session_state.jobsafe_page = "Dashboard"
                st.rerun()

    def dashboard_page(self, user):
        """Dashboard showing session predictions separately from dataset labels."""
        st.markdown(
            f'<div style="display:flex;align-items:center;justify-content:space-between;gap:12px">'
            f'<div><div style="font-size:2rem;font-weight:850">Welcome back, <span style="color:#a34cff">{user}</span> 👋</div>'
            f'<div class="small-muted">Detect and avoid fake job postings using Machine Learning &amp; Deep Learning.</div></div>'
            f'<div class="small-muted">🛡️ Fake Job Detection</div></div>',
            unsafe_allow_html=True
        )
        st.write("")
        history = st.session_state.get("jobsafe_history", [])
        total = len(history)

        # Count prediction outcomes safely. In particular, bool("False") is
        # True in Python, which previously made genuine jobs appear as fake.
        def _is_fake_history_item(item):
            value = item.get("is_fake")
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return value == 1
            if isinstance(value, str):
                normalized = value.strip().lower()
                if normalized in {"true", "1", "fake", "fraudulent"}:
                    return True
                if normalized in {"false", "0", "genuine", "real"}:
                    return False

            result = str(item.get("Result", item.get("prediction", ""))).strip().lower()
            return result in {"fake", "fraudulent", "1", "true"}

        fake_total = sum(1 for item in history if _is_fake_history_item(item))
        genuine_total = total - fake_total
        loaded = len(self.predictor.models) if self.predictor else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Jobs Analyzed This Session", f"{total:,}")
        c2.metric("Predicted Genuine", f"{genuine_total:,}")
        c3.metric("Predicted Fake", f"{fake_total:,}")
        c4.metric("Models Loaded", str(loaded))

        # Show only datasets explicitly uploaded by the user in this session.
        uploaded_datasets = st.session_state.get("jobsafe_uploaded_datasets", [])
        if uploaded_datasets:
            summary = self._dataset_summary(uploaded_datasets)
            st.markdown("### Uploaded Dataset Distribution")
            d1, d2, d3 = st.columns(3)
            d1.metric("Total Uploaded Records", f"{summary['total']:,}")
            d2.metric("Genuine Labels (0)", f"{summary['genuine']:,}")
            d3.metric("Fake Labels (1)", f"{summary['fake']:,}")
            st.caption(f"Aggregated from {len(uploaded_datasets)} uploaded dataset file(s). These are dataset labels, not live predictions.")
        else:
            st.info("No dataset uploaded yet. Open Dataset from the sidebar and upload one or more CSV files to display their actual label distribution here.")

        st.markdown(
            '<div class="hero-panel"><div style="font-size:1.75rem;font-weight:850;color:white">Check a Job Posting</div>'
            '<div style="color:#f0eaff;font-size:1rem">Enter job details or paste a job description to predict whether it is Genuine or Fake.</div>'
            '<div style="color:#d9caff;font-size:.9rem;margin-top:6px">Use the Check Job (Prediction) page for full job details, file upload, or sample data.</div></div>',
            unsafe_allow_html=True
        )
        st.write("")
        left, right = st.columns([1.25, .85], gap="large")
        with left:
            st.markdown('<div class="section-card"><h3 style="margin-top:0">🕒 Recent Predictions</h3></div>', unsafe_allow_html=True)
            prediction_filter = st.selectbox(
                "Filter predictions",
                ["All Jobs", "Genuine", "Fake"],
                index=0,
                key="dashboard_prediction_filter",
                help="All Jobs shows every saved prediction. Genuine and Fake show only that result."
            )
            if prediction_filter == "Genuine":
                filtered_history = [item for item in history if not _is_fake_history_item(item)]
            elif prediction_filter == "Fake":
                filtered_history = [item for item in history if _is_fake_history_item(item)]
            else:
                filtered_history = history

            filtered_total = len(filtered_history)
            filtered_fake = sum(1 for item in filtered_history if _is_fake_history_item(item))
            filtered_genuine = filtered_total - filtered_fake
            st.caption(f"Showing {filtered_total:,} of {total:,} predictions")
            if filtered_history:
                recent = pd.DataFrame(filtered_history[:5])
                display_cols = [c for c in ["Model", "Job Title", "Result", "Confidence"] if c in recent.columns]
                st.dataframe(recent[display_cols], width="stretch", hide_index=True)
            else:
                st.info(f"No {prediction_filter.lower()} predictions found in your history.")
            if st.button("View All Predictions →"):
                st.session_state.jobsafe_page = "My Predictions"
                st.rerun()
        with right:
            st.markdown('<div class="section-card"><h3 style="margin-top:0">◔ Prediction History Overview</h3></div>', unsafe_allow_html=True)
            if filtered_total:
                chart_labels = ["Predicted Genuine", "Predicted Fake"]
                chart_values = [filtered_genuine, filtered_fake]
                fig = px.pie(names=chart_labels, values=chart_values, hole=.68,
                             color=chart_labels,
                             color_discrete_map={"Predicted Genuine": "#24d487", "Predicted Fake": "#ff5b78"})
                fig.update_traces(textposition="inside", textinfo="percent", hovertemplate="%{label}: %{value} (%{percent})<extra></extra>")
                fig.update_layout(height=245, margin=dict(l=5, r=5, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                                  plot_bgcolor="rgba(0,0,0,0)", font_color="#f5f2ff", showlegend=True,
                                  legend=dict(orientation="h", y=-.08))
                st.plotly_chart(fig, width="stretch")
                pct_genuine = filtered_genuine / filtered_total * 100
                pct_fake = filtered_fake / filtered_total * 100
                m1, m2 = st.columns(2)
                m1.metric("Genuine", f"{filtered_genuine:,}", f"{pct_genuine:.1f}%")
                m2.metric("Fake", f"{filtered_fake:,}", f"{pct_fake:.1f}%")
            else:
                st.caption("No matching prediction data yet. Analyze jobs to populate this chart.")
            st.markdown("**Quick Actions**")
            qa1, qa2 = st.columns(2)
            with qa1:
                if st.button("🔎 Predict a Job", width="stretch"):
                    st.session_state.jobsafe_page = "Check Job (Prediction)"; st.rerun()
                if st.button("📋 My Predictions", width="stretch"):
                    st.session_state.jobsafe_page = "My Predictions"; st.rerun()
            with qa2:
                if st.button("📊 View Analytics", width="stretch"):
                    st.session_state.jobsafe_page = "Analytics"; st.rerun()
                if st.button("🧠 Model Details", width="stretch"):
                    st.session_state.jobsafe_page = "Model Information"; st.rerun()

    def auth_page(self):
        """Two-column authentication screen matching the supplied reference."""
        left, right = st.columns([1.05, 0.95], gap="large", vertical_alignment="center")
        with left:
            st.markdown(
                '<div style="display:flex;align-items:center;gap:15px;margin:4px 0 42px">'
                '<div style="font-size:4.2rem;line-height:1;color:#c39aff;filter:drop-shadow(0 0 12px rgba(151,82,255,.5))">🛡️</div>'
                '<div><div class="brand-title">Fake Job <span>Detection</span></div>'
                '<div class="small-muted" style="font-size:1.15rem">Fake Job Prediction System</div></div></div>',
                unsafe_allow_html=True
            )
            st.markdown('<div class="hero-title">Detect Fake Job<br>Postings with <span>AI</span></div>', unsafe_allow_html=True)
            st.markdown(
                '<div style="font-size:1.12rem;line-height:1.62;color:#c2c1db;margin:18px 0 30px;max-width:590px">'
                'An intelligent system using Machine Learning and Deep Learning to identify whether a job posting is Genuine or Fake.</div>',
                unsafe_allow_html=True
            )
            feature_col, illustration_col = st.columns([0.82, 1.18], gap="small", vertical_alignment="center")
            with feature_col:
                features = [
                    ("🛡️", "AI-Powered Detection"),
                    ("⚡", "High Accuracy"),
                    ("▥", "Detailed Analysis"),
                    ("◷", "Prediction History"),
                ]
                for symbol, label in features:
                    st.markdown(
                        f'<div style="display:flex;align-items:center;gap:12px;margin:17px 0;color:#f5f1ff;font-size:1.00rem;font-weight:700">'
                        f'<span style="flex:0 0 48px;width:48px;height:48px;display:grid;place-items:center;border-radius:14px;background:rgba(112,67,194,.24);color:#a75cff;font-size:1.45rem">{symbol}</span>{label}</div>',
                        unsafe_allow_html=True
                    )
            with illustration_col:
                st.markdown("""
            <div style="margin:0 auto;max-width:100%;text-align:center;transform:translateY(0);filter:drop-shadow(0 14px 22px rgba(92,49,220,.35))">
              <svg viewBox="0 0 560 330" width="100%" role="img" aria-label="Fake job detection illustration">
                <defs>
                  <linearGradient id="screen" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#c8b5ff"/><stop offset="1" stop-color="#8171dc"/></linearGradient>
                  <linearGradient id="laptop" x1="0" x2="1"><stop stop-color="#8c67ed"/><stop offset="1" stop-color="#352078"/></linearGradient>
                </defs>
                <g fill="none" stroke="#854cff" stroke-width="2" opacity=".55"><path d="M70 85 150 35 245 75 330 25 455 100"/><circle cx="70" cy="85" r="5" fill="#9d63ff"/><circle cx="150" cy="35" r="5" fill="#9d63ff"/><circle cx="245" cy="75" r="5" fill="#9d63ff"/><circle cx="330" cy="25" r="5" fill="#9d63ff"/><circle cx="455" cy="100" r="5" fill="#9d63ff"/></g>
                <path d="M142 92 392 57Q408 55 410 72L438 244 162 269 126 115Q123 98 142 92Z" fill="#17194b" stroke="#a78bff" stroke-width="5"/>
                <rect x="160" y="91" width="238" height="145" rx="13" fill="url(#screen)" transform="rotate(-5 160 91)"/>
                <g transform="rotate(-5 280 160)" fill="#29205e"><text x="188" y="128" font-size="25" font-weight="800">JOB</text><rect x="188" y="144" width="150" height="7" rx="3" opacity=".3"/><rect x="188" y="160" width="120" height="7" rx="3" opacity=".3"/><rect x="188" y="180" width="15" height="15" rx="3" fill="#24d487"/><path d="m191 187 5 5 10-12" stroke="white" stroke-width="3" fill="none"/><rect x="213" y="184" width="120" height="7" rx="3" opacity=".3"/></g>
                <path d="M105 268 440 238 497 270Q504 278 488 282L156 310Q141 311 132 302Z" fill="url(#laptop)" stroke="#a78bff" stroke-width="3"/>
                <g fill="#34246f"><path d="m183 273 216-20 33 14-218 22Z"/><path d="m232 291 98-9 11 5-98 10Z"/></g>
                <circle cx="397" cy="169" r="47" fill="#1e1854" stroke="#8d72ff" stroke-width="8"/><circle cx="397" cy="169" r="31" fill="#23d487"/><path d="m380 169 12 12 24-28" fill="none" stroke="white" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/><path d="m430 204 33 40" stroke="#9e83ff" stroke-width="15" stroke-linecap="round"/>
                <g transform="translate(35 194)"><ellipse cx="49" cy="96" rx="43" ry="10" fill="#39237e"/><rect x="19" y="33" width="62" height="60" rx="24" fill="#8d73ed" stroke="#bdaaff" stroke-width="4"/><circle cx="50" cy="35" r="31" fill="#9b86f4" stroke="#c4b5ff" stroke-width="4"/><rect x="28" y="23" width="44" height="25" rx="12" fill="#18194a"/><circle cx="40" cy="35" r="4" fill="#42e6ff"/><circle cx="60" cy="35" r="4" fill="#42e6ff"/><path d="M40 58q10 9 20 0" fill="none" stroke="#30216f" stroke-width="3" stroke-linecap="round"/><circle cx="18" cy="43" r="9" fill="#8d73ed" stroke="#c4b5ff" stroke-width="3"/><circle cx="82" cy="43" r="9" fill="#8d73ed" stroke="#c4b5ff" stroke-width="3"/></g>
                <g transform="rotate(-10 380 248)"><rect x="346" y="229" width="112" height="37" rx="7" fill="#e94264" stroke="#ff9bad" stroke-width="3"/><text x="402" y="254" text-anchor="middle" font-size="19" font-weight="900" fill="white">⚠ FAKE</text></g>
              </svg>
            </div>
            """, unsafe_allow_html=True)

        # Apply a pending mode change before the keyed radio widget is instantiated.
        # Streamlit forbids changing a widget's own session-state key later in the same run.
        if st.session_state.pop("jobsafe_auth_switch_to_login", False):
            st.session_state["jobsafe_auth_mode_ref"] = "⇥  Login"

        with right:
            # Real Streamlit bordered container ensures every auth element is inside the same card.
            st.markdown('<div class="auth-card-anchor">', unsafe_allow_html=True)
            with st.container(border=True):
                mode = st.radio(
                    "Account", ["⇥  Login", "♙  Sign Up"], horizontal=True,
                    label_visibility="collapsed", key="jobsafe_auth_mode_ref"
                )
                is_signup = mode == "♙  Sign Up"
                auth_notice = st.session_state.pop("jobsafe_auth_notice", None)
                if auth_notice:
                    st.success(auth_notice)
                st.markdown(
                    f"<h2 style='text-align:center;font-size:2rem;margin:12px 0 8px;color:#fff'>{'Create Your Account' if is_signup else 'Welcome Back'}</h2>"
                    f"<p style='text-align:center;color:#c9c4df;margin:0 0 24px'>{'Join Fake Job Detection and start detecting fake job postings' if is_signup else 'Login to continue to Fake Job Detection'}</p>",
                    unsafe_allow_html=True
                )
                with st.form("jobsafe_auth_form_ref", clear_on_submit=False):
                    name = st.text_input("Full Name", placeholder="Full Name", label_visibility="collapsed", key="auth_full_name_ref") if is_signup else ""
                    email = st.text_input("Email Address", placeholder="Email Address", label_visibility="collapsed", key="auth_email_ref")
                    password = st.text_input("Password", type="password", placeholder="Password", label_visibility="collapsed", key="auth_password_ref")
                    confirm = st.text_input("Confirm Password", type="password", placeholder="Confirm Password", label_visibility="collapsed", key="auth_confirm_password_ref") if is_signup else password
                    st.markdown("<div style='height:5px'></div>", unsafe_allow_html=True)
                    submitted = st.form_submit_button("♙  Sign Up" if is_signup else "⇥  Login", width="stretch")
                if submitted:
                    normalized_email = email.strip().lower()
                    if not normalized_email or not password:
                        st.error("Please enter your Gmail address and password.")
                    elif is_signup:
                        if password != confirm:
                            st.error("Passwords do not match.")
                        else:
                            success, message = register_user(name, normalized_email, password)
                            if success:
                                # Defer changing the radio value until the next run, before
                                # the radio widget is instantiated.
                                st.session_state["jobsafe_auth_switch_to_login"] = True
                                st.session_state["jobsafe_auth_notice"] = message
                                st.rerun()
                            else:
                                st.error(message)
                    else:
                        success, user_name = authenticate_user(normalized_email, password)
                        if success:
                            st.session_state.jobsafe_authenticated = True
                            st.session_state.jobsafe_user = user_name
                            st.session_state.jobsafe_page = "Dashboard"
                            st.rerun()
                        else:
                            st.error("Invalid Gmail address or password. Please sign up first if you do not have an account.")
                st.markdown(
                    f"<p style='text-align:center;color:#c6c2dc;margin:18px 0 0'>{'Already have an account?' if is_signup else 'Don’t have an account?'} "
                    f"<span style='color:#ad5aff;font-weight:750'>{'Login' if is_signup else 'Sign Up'}</span></p>",
                    unsafe_allow_html=True
                )
            st.markdown('</div>', unsafe_allow_html=True)
            st.caption("Accounts are saved locally in users.json. Passwords are stored as salted hashes. For a public production deployment, use a dedicated authentication service and secure database.")

    def prediction_history_page(self):
        """Show predictions made in the current app session."""
        st.subheader("Recent Predictions")
        history = st.session_state.get("jobsafe_history", [])
        if not history:
            st.info("No predictions yet. Use Check Job (Prediction) to analyze a job posting.")
            return
        df = pd.DataFrame(history)
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button("Download Prediction History", df.to_csv(index=False), "fake_job_prediction_history.csv", "text/csv")

    def model_information_page(self):
        """Explain the model implementations included in the uploaded source project."""
        st.subheader("Models in This Project")
        models = [
           
            ("Logistic Regression", "Traditional supervised ML baseline for binary classification."),
            ("Random Forest", "Ensemble of decision trees for tabular job-posting features."),
            ("XGBoost", "Gradient-boosted tree classifier for structured features.")

        ]
        cols = st.columns(2)
        for i, (name, description) in enumerate(models):
            with cols[i % 2]:
                st.markdown(f'<div class="feature-chip"><b>{name}</b><br><span class="small-muted">{description}</span></div>', unsafe_allow_html=True)
        loaded = list(self.predictor.models.keys()) if self.predictor else []
        st.markdown("#### Current trained model files loaded")
        if loaded:
            st.success("Loaded: " + ", ".join(model.upper() for model in loaded))
        else:
            st.warning("No trained model files are currently loaded. Train models or place their saved files in the models/ folder.")

    def sidebar(self):
        """Navigation sidebar matching the supplied dashboard design."""
        st.sidebar.markdown('<div class="sidebar-brand">🛡️ Fake Job <span>Detection</span></div>', unsafe_allow_html=True)
        st.sidebar.caption("Fake Job Prediction System")
        st.sidebar.markdown("---")
        pages = ["Dashboard","Check Job (Prediction)","My Predictions","Analytics","Model Information","Dataset","Training","Batch Analysis","Settings"]
        current = st.session_state.get("jobsafe_page","Dashboard")
        selected = st.sidebar.radio("MAIN MENU", pages, index=pages.index(current) if current in pages else 0, label_visibility="collapsed")
        st.session_state.jobsafe_page = selected
        st.sidebar.markdown("---")
        available_models = list(self.predictor.models.keys()) if self.predictor else []
        options = available_models + (["ensemble"] if available_models else [])
        if not options:
            options = ["ensemble"]
        selected_model = st.sidebar.selectbox("Prediction Model", options, index=len(options)-1,
            format_func=lambda x: "Ensemble" if x == "ensemble" else x.replace("_"," ").title())
        st.session_state["selected_model"] = selected_model
        st.sidebar.slider("Fake Probability Threshold", min_value=0.0, max_value=1.0, value=0.35, step=0.05, key="confidence_threshold", help="Predict FAKE when the estimated probability of fraudulent class 1 reaches this value.")
        st.sidebar.markdown("---")
        st.sidebar.caption(f"Signed in as {st.session_state.get('jobsafe_user','User')}")
        if st.sidebar.button("Log Out", width="stretch"):
            st.session_state.jobsafe_authenticated = False
            st.session_state.pop("jobsafe_user", None)
            st.session_state.jobsafe_page = "Dashboard"
            st.rerun()

    def analyze_job_posting(self):
        """Analyze a single job posting."""
        st.header("🔍 Analyze Job Posting")
        
        # Input method selection
        input_method = st.radio(
            "Choose input method:",
            ["Text Input", "File Upload", "Sample Data"],
            horizontal=True
        )
        
        job_data = None
        
        if input_method == "Text Input":
            job_data = self.text_input_form()
        
        elif input_method == "File Upload":
            job_data = self.file_upload_form()
        
        elif input_method == "Sample Data":
            job_data = self.sample_data_form()
        
        # Analyze if we have data
        if job_data:
            self.perform_analysis(job_data)
    
    def text_input_form(self):
        """Form for text input."""
        st.subheader("Enter Job Posting Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            title = st.text_input("Job Title", placeholder="e.g., Software Engineer")
            location = st.text_input("Location", placeholder="e.g., San Francisco, CA")
            department = st.selectbox("Department", ["Engineering", "Data Science", "Product", "Design", "Sales", "Marketing", "Other"])
            salary_range = st.text_input("Salary Range", placeholder="e.g., $80k-$120k")
            company_profile = st.text_area("Company Profile", placeholder="Brief description of the company...")
        
        with col2:
            employment_type = st.selectbox("Employment Type", ["Full-time", "Part-time", "Contract", "Freelance"])
            required_experience = st.selectbox("Required Experience", ["Entry level", "Mid level", "Senior level", "No experience"])
            required_education = st.selectbox("Required Education", ["High School", "Some College", "Bachelor", "Master", "PhD"])
            telecommuting = st.checkbox("Telecommuting Available")
            has_company_logo = st.checkbox("Company Logo Available")
        
        description = st.text_area("Job Description", height=150, placeholder="Detailed job description...")
        requirements = st.text_area("Requirements", height=100, placeholder="Job requirements and qualifications...")
        benefits = st.text_area("Benefits", height=100, placeholder="Benefits and perks...")
        
        if st.button("Analyze Job Posting", type="primary"):
            if title and description:
                return {
                    'title': title,
                    'location': location,
                    'department': department,
                    'salary_range': salary_range,
                    'company_profile': company_profile,
                    'description': description,
                    'requirements': requirements,
                    'benefits': benefits,
                    'employment_type': employment_type,
                    'required_experience': required_experience,
                    'required_education': required_education,
                    'telecommuting': 1 if telecommuting else 0,
                    'has_company_logo': 1 if has_company_logo else 0,
                    'has_questions': 0,
                    'industry': department,
                    'function': department
                }
            else:
                st.error("Please provide at least a job title and description.")
        
        return None
    
    def file_upload_form(self):
        """Form for file upload."""
        st.subheader("Upload Job Posting File")
        
        uploaded_file = st.file_uploader(
            "Choose a JSON or CSV file",
            type=['json', 'csv'],
            help="Upload a file containing job posting data"
        )
        
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.json'):
                    job_data = json.load(uploaded_file)
                else:
                    df = pd.read_csv(uploaded_file)
                    job_data = df.to_dict('records')[0] if len(df) > 0 else None
                
                if job_data:
                    st.success("File uploaded successfully!")
                    st.json(job_data)
                    return job_data
                else:
                    st.error("No valid job data found in file.")
            
            except Exception as e:
                st.error(f"Error reading file: {e}")
        
        return None
    
    def sample_data_form(self):
        """Form for sample data testing."""
        st.subheader("Test with Sample Data")
        
        sample_type = st.radio(
            "Choose sample type:",
            ["Real Job Posting", "Fake Job Posting"],
            horizontal=True
        )
        
        if sample_type == "Real Job Posting":
            job_data = create_sample_job_posting()
            st.info("Using sample real job posting")
        else:
            job_data = create_fake_job_posting()
            st.info("Using sample fake job posting")
        
        # Display sample data
        with st.expander("View Sample Data"):
            st.json(job_data)
        
        if st.button("Analyze Sample", type="primary"):
            return job_data
        
        return None
    
    def perform_analysis(self, job_data):
        """Perform analysis on job data."""
        st.markdown("---")
        st.subheader("📊 Analysis Results")
        
        # Get selected model
        available_models = list(self.predictor.models.keys())
        selected_model = st.session_state.get('selected_model', 'ensemble')
        
        threshold = float(st.session_state.get("confidence_threshold", 0.35))
        if selected_model == 'ensemble':
            result = self.predictor.ensemble_predict(job_data, threshold=threshold)
            self.display_ensemble_results(result, job_data)
            saved_result = {"Model": "Ensemble", "Job Title": job_data.get("title", "Untitled job"), "Result": "FAKE" if result.get("is_fake") else "GENUINE", "Confidence": f"{result.get('confidence', 0):.1%}", "is_fake": bool(result.get("is_fake"))}
        else:
            if selected_model in self.predictor.models:
                result = self.predictor.predict_single(selected_model, job_data, threshold=threshold)
                self.display_single_results(result, selected_model, job_data)
                saved_result = {"Model": selected_model.upper(), "Job Title": job_data.get("title", "Untitled job"), "Result": "FAKE" if result.get("is_fake") else "GENUINE", "Confidence": f"{result.get('confidence', 0):.1%}", "is_fake": bool(result.get("is_fake"))}
            else:
                st.error(f"Model {selected_model} not available")
                return
        history = st.session_state.setdefault("jobsafe_history", [])
        history.insert(0, saved_result)
    
    def display_ensemble_results(self, result, job_data):
        """Display ensemble prediction results."""
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Ensemble Prediction",
                "FAKE" if result['is_fake'] else "REAL",
                delta=f"{result['confidence']:.1%} confidence"
            )
        
        with col2:
            st.metric(
                "Model Agreement",
                f"{result['model_agreement']:.1%}",
                help="Percentage of models that agree on the prediction"
            )
        
        with col3:
            st.metric(
                "Average Fake Probability",
                f"{result['ensemble_probability']:.1%}",
                help="Mean estimated probability of fraudulent class 1 across loaded models"
            )
        
        st.caption(f"Decision rule: FAKE when average fake probability ≥ {result.get('decision_threshold', 0.35):.0%}. Confidence is the probability of the selected class; model agreement is shown separately.")
        # Individual model results
        st.subheader("Individual Model Predictions")
        
        model_results = []
        for model, pred in result['individual_predictions'].items():
            prob = result['individual_probabilities'][model]
            model_results.append({
                'Model': model.upper(),
                'Prediction': 'FAKE' if pred else 'REAL',
                'Fake Probability': f"{prob:.1%}",
                'Prediction Confidence': f"{prob:.1%}" if pred else f"{1-prob:.1%}"
            })
        
        results_df = pd.DataFrame(model_results)
        st.dataframe(results_df, width="stretch")
        
        # Visualization
        self.plot_ensemble_results(result)
    
    def display_single_results(self, result, model_name, job_data):
        """Display single model prediction results."""
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                "Prediction",
                "FAKE" if result['is_fake'] else "REAL",
                delta=f"{result['confidence']:.1%} confidence"
            )
        
        with col2:
            st.metric(
                "Probability",
                f"{result['probability']:.1%}",
                help="Model's confidence in the prediction"
            )
        
        # Confidence visualization
        fig = go.Figure()
        fig.add_trace(go.Indicator(
            mode="gauge+number+delta",
            value=result['probability'] * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f"{model_name.upper()} Confidence"},
            delta={'reference': 50},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgray"},
                    {'range': [30, 70], 'color': "gray"},
                    {'range': [70, 100], 'color': "darkgray"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 50
                }
            }
        ))
        
        fig.update_layout(height=300)
        st.plotly_chart(fig, width="stretch")
    
    def plot_ensemble_results(self, result):
        """Plot ensemble results."""
        models = list(result['individual_probabilities'].keys())
        probabilities = list(result['individual_probabilities'].values())
        
        fig = go.Figure(data=[
            go.Bar(
                x=models,
                y=probabilities,
                text=[f"{p:.1%}" for p in probabilities],
                textposition='auto',
                marker_color=['red' if p >= result.get('decision_threshold', 0.35) else 'green' for p in probabilities]
            )
        ])
        
        fig.update_layout(
            title="Individual Model Fake Probabilities (Class 1)",
            xaxis_title="Model",
            yaxis_title="Fake Probability",
            yaxis=dict(range=[0, 1]),
            height=400
        )
        
        st.plotly_chart(fig, width="stretch")
    
    def model_performance(self):
        """Evaluate every loaded model against the latest CSV uploaded in this session."""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        import hashlib

        st.header("📊 Model Performance")
        datasets = st.session_state.get("jobsafe_uploaded_datasets", [])
        source_df = datasets[-1].get("data") if datasets else st.session_state.get("jobsafe_batch_source_df")
        source_name = datasets[-1].get("name", "Uploaded CSV") if datasets else st.session_state.get("jobsafe_batch_file_name", "Uploaded CSV")

        if source_df is None or not isinstance(source_df, pd.DataFrame) or source_df.empty:
            st.warning("Upload a CSV first from Dataset in the sidebar (or Batch Analysis). Model Performance will evaluate the models against that current file.")
            return
        if not self.predictor or not self.predictor.models:
            st.error("No trained models are loaded. Check the models folder and model loading status.")
            return

        st.success(f"Live evaluation source: {source_name} · {len(source_df):,} rows · {len(self.predictor.models)} loaded model(s)")
        label_col = next((c for c in source_df.columns if str(c).strip().lower() in
                          {"fraudulent", "is_fake", "fake", "label", "target", "class"}), None)
        working_df = source_df.copy()
        y_all = None
        if label_col:
            y_all = pd.to_numeric(working_df[label_col], errors="coerce")
            valid_mask = y_all.isin([0, 1])
            if not valid_mask.any():
                y_all = None
            else:
                working_df = working_df.loc[valid_mask].copy()
                y_all = y_all.loc[valid_mask].astype(int)
                st.caption(f"Ground-truth column: {label_col} (0 = Genuine, 1 = Fake). Evaluating {len(working_df):,} labelled rows.")
        else:
            st.info("This CSV has no recognized ground-truth label column. The page will run live predictions and show Genuine/Fake prediction distributions. Accuracy, precision, recall, F1 and ROC-AUC cannot be calculated without actual labels.")

        threshold = float(st.session_state.get("confidence_threshold", 0.35))
        st.caption(f"Fake decision threshold: {threshold:.0%}")
        fingerprint_source = working_df.to_csv(index=False).encode("utf-8", errors="replace")
        fingerprint = hashlib.sha256(fingerprint_source + str(sorted(self.predictor.models.keys())).encode() + str(threshold).encode()).hexdigest()
        cache_key = "jobsafe_live_model_performance"
        cached = st.session_state.get(cache_key)
        if cached and cached.get("fingerprint") == fingerprint:
            evaluated = cached["results"]
        else:
            evaluated = {}
            progress = st.progress(0, text="Evaluating models on the uploaded CSV...")
            model_names = list(self.predictor.models.keys())
            for model_index, model_name in enumerate(model_names):
                probabilities, predictions = [], []
                errors = []
                for row_idx, (_, row) in enumerate(working_df.iterrows()):
                    job_data = row.drop(labels=[label_col], errors="ignore").where(pd.notna(row), None).to_dict()
                    try:
                        pred = self.predictor.predict_single(model_name, job_data, threshold=threshold)
                        probability = float(pred.get("probability", pred.get("fake_probability", 0.0)))
                        is_fake = bool(pred.get("is_fake", probability >= threshold))
                        probabilities.append(min(1.0, max(0.0, probability)))
                        predictions.append(int(is_fake))
                    except Exception as exc:
                        errors.append(f"Row {row_idx + 1}: {exc}")
                        probabilities.append(float("nan"))
                        predictions.append(-1)
                evaluated[model_name] = {"probabilities": probabilities, "predictions": predictions, "errors": errors}
                progress.progress((model_index + 1) / len(model_names), text=f"Evaluated {model_name}...")
            progress.empty()
            st.session_state[cache_key] = {"fingerprint": fingerprint, "results": evaluated}

        metric_rows = []
        distribution_rows = []
        for model_name, result in evaluated.items():
            preds = np.asarray(result["predictions"], dtype=int)
            probs = np.asarray(result["probabilities"], dtype=float)
            valid_pred = preds >= 0
            fake_count = int(np.sum(preds[valid_pred] == 1))
            genuine_count = int(np.sum(preds[valid_pred] == 0))
            distribution_rows.append({"Model": model_name.upper(), "Predicted Genuine": genuine_count,
                                      "Predicted Fake": fake_count,
                                      "Genuine %": genuine_count / max(1, genuine_count + fake_count) * 100,
                                      "Fake %": fake_count / max(1, genuine_count + fake_count) * 100})
            if y_all is not None:
                actual = y_all.to_numpy()
                good = valid_pred & np.isfinite(probs)
                if good.sum() == 0:
                    continue
                yt, yp, pp = actual[good], preds[good], probs[good]
                auc_value = roc_auc_score(yt, pp) if len(np.unique(yt)) == 2 else np.nan
                metric_rows.append({"Model": model_name.upper(),
                                    "Accuracy": accuracy_score(yt, yp),
                                    "Precision": precision_score(yt, yp, zero_division=0),
                                    "Recall": recall_score(yt, yp, zero_division=0),
                                    "F1-Score": f1_score(yt, yp, zero_division=0),
                                    "ROC-AUC": auc_value,
                                    "Rows Evaluated": int(good.sum())})

        if y_all is not None:
            if len(np.unique(y_all)) < 2:
                st.warning("The uploaded CSV contains only one actual class. Accuracy/precision/recall/F1 are shown, but ROC-AUC is unavailable because both Genuine and Fake labels are required.")
            if metric_rows:
                metrics_df = pd.DataFrame(metric_rows)
                st.subheader("Live Test Metrics — Uploaded CSV")
                st.dataframe(metrics_df.style.format({c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]}), width="stretch", hide_index=True)
                plot_df = metrics_df.copy()
                for c in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]:
                    plot_df[c] = pd.to_numeric(plot_df[c], errors="coerce")
                self.plot_performance_metrics(plot_df)
            else:
                st.error("Models could not produce valid predictions for the uploaded rows. Check that the CSV has the required job-posting columns and that preprocessing matches the trained models.")
        else:
            st.subheader("Live Prediction Distribution — Uploaded CSV")
            dist_df = pd.DataFrame(distribution_rows)
            st.dataframe(dist_df, width="stretch", hide_index=True)
            if not dist_df.empty:
                fig = go.Figure()
                fig.add_trace(go.Bar(name="Genuine", x=dist_df["Model"], y=dist_df["Predicted Genuine"], marker_color="#20c997"))
                fig.add_trace(go.Bar(name="Fake", x=dist_df["Model"], y=dist_df["Predicted Fake"], marker_color="#ef476f"))
                fig.update_layout(barmode="stack", title="Predicted Genuine vs Fake jobs per model", yaxis_title="Number of jobs", height=420)
                st.plotly_chart(fig, width="stretch")

        for model_name, result in evaluated.items():
            if result.get("errors"):
                with st.expander(f"{model_name.upper()} prediction warnings ({len(result['errors'])})"):
                    st.code("\n".join(result["errors"][:5]))
        st.caption("These results are calculated from the current uploaded CSV and the currently loaded model files. Upload a different CSV to trigger a fresh evaluation. Uploading data does not retrain the models.")

    def plot_performance_metrics(self, df):
        """Plot performance metrics."""
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=metrics,
            specs=[[{"type": "bar"}, {"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}, {"type": "scatter"}]]
        )
        
        for i, metric in enumerate(metrics):
            row = (i // 3) + 1
            col = (i % 3) + 1
            
            values = pd.to_numeric(df[metric], errors="coerce").tolist()
            
            if metric == 'ROC-AUC':
                fig.add_trace(
                    go.Scatter(x=df['Model'], y=values, mode='lines+markers', connectgaps=False),
                    row=row, col=col
                )
            else:
                fig.add_trace(
                    go.Bar(x=df['Model'], y=values),
                    row=row, col=col
                )
        
        fig.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig, width="stretch")
    
    def training_dashboard(self):
        """Training dashboard."""
        st.header("📈 Training Dashboard")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Train New Model")
            
            model_type = st.selectbox(
                "Select Model Type",
                ["lstm", "bert", "logistic", "svm", "random_forest", "xgboost"]
            )
            
            epochs = st.number_input("Epochs", min_value=1, max_value=100, value=10)
            learning_rate = st.number_input("Learning Rate", min_value=0.0001, max_value=0.1, value=0.001, format="%.4f")
            
            if st.button("Start Training", type="primary"):
                with st.spinner("Training model..."):
                    try:
                        # Initialize trainer
                        if self.trainer is None:
                            self.trainer = ModelTrainer()
                        
                        # Load data
                        train_data, val_data, test_data = self.trainer.load_data()
                        
                        # Train model
                        result = self.trainer.train_model(
                            model_type, train_data, val_data,
                            num_epochs=epochs,
                            learning_rate=learning_rate
                        )
                        
                        # Evaluate the newly trained model on the held-out test split.
                        metrics = self.trainer.evaluate_model(model_type, test_data)

                        # Persist the latest metrics. Previously this UI training path did
                        # not update training_results.yaml, while Analytics only read that
                        # file; consequently the displayed performance stayed stale.
                        performance_path = Path("results/training_results.yaml")
                        performance_path.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            saved_results = yaml.safe_load(performance_path.read_text(encoding="utf-8")) or {}
                            if not isinstance(saved_results, dict):
                                saved_results = {}
                        except (OSError, yaml.YAMLError):
                            saved_results = {}

                        saved_results[model_type] = {
                            "model_path": str(result.get("model_path", f"models/{model_type}_model.pkl")),
                            "test_metrics": {key: float(value) for key, value in metrics.items()
                                             if isinstance(value, (int, float, np.integer, np.floating))},
                            "error": None,
                        }
                        temp_path = performance_path.with_suffix(".yaml.tmp")
                        temp_path.write_text(
                            yaml.safe_dump(saved_results, sort_keys=False), encoding="utf-8"
                        )
                        temp_path.replace(performance_path)

                        st.success(f"Training completed! Model saved as {result['model_path']}")
                        st.success("Latest test metrics saved. Open Analytics / Model Performance to view the updated results.")
                        
                        # Display metrics
                        st.subheader("Test Results")
                        for metric, value in metrics.items():
                            st.metric(metric.title(), f"{value:.3f}")
                    
                    except Exception as e:
                        st.error(f"Training failed: {e}")
        
        with col2:
            st.subheader("Training History")
            
            # Display training history if available
            history_file = f"results/{model_type}_training_history.png"
            if Path(history_file).exists():
                st.image(history_file, caption="Training History")
            else:
                st.info("No training history available. Train a model first.")
    
    def batch_analysis(self):
        """Analyze the currently uploaded CSV; a new upload replaces the old one."""
        from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                     f1_score, confusion_matrix)
        import hashlib

        st.header("📋 Batch Analysis")
        uploaded_file = st.file_uploader(
            "Upload one CSV file with multiple job postings",
            type=["csv"],
            accept_multiple_files=False,
            key="batch_analysis_csv",
            help="Uploading another CSV replaces the previous batch. For evaluation, include fraudulent (0 = genuine, 1 = fake)."
        )
        if uploaded_file is None:
            st.info("Upload a CSV file to begin batch analysis. The previous batch is not used when no file is selected.")
            return

        try:
            file_bytes = uploaded_file.getvalue()
            signature = hashlib.sha256(file_bytes).hexdigest()
            previous_signature = st.session_state.get("jobsafe_batch_file_signature")
            if signature != previous_signature:
                # A newly uploaded file replaces the previous active CSV across the app.
                st.session_state.pop("jobsafe_last_batch_results", None)
                st.session_state["jobsafe_batch_file_signature"] = signature
                st.session_state["jobsafe_batch_file_name"] = uploaded_file.name
                st.session_state.pop("jobsafe_dataset_file_signature", None)
                st.session_state["jobsafe_dataset_uploader"] = None

            df = pd.read_csv(pd.io.common.BytesIO(file_bytes))
            if not df.empty:
                st.session_state["jobsafe_uploaded_datasets"] = [{"name": uploaded_file.name, "data": df.copy()}]
            if df.empty:
                st.warning("The uploaded CSV contains no rows.")
                return

            st.success(f"Current file: {uploaded_file.name} · {len(df):,} job postings")
            st.subheader("Current Uploaded CSV — All Records")
            st.dataframe(df, width="stretch", hide_index=True)
            st.session_state["jobsafe_batch_source_df"] = df.copy()

            available = list(self.predictor.models.keys())
            options = available + (["ensemble"] if available else [])
            if not options:
                st.error("No trained models are loaded.")
                return
            model_type = st.selectbox("Select Model for Analysis", options, key="batch_model")
            threshold = float(st.session_state.get("confidence_threshold", 0.35))
            st.caption(f"Decision threshold: {threshold:.0%}. A job is flagged FAKE when its fake probability is at least this value.")

            if not st.button("Analyze All Job Postings", type="primary", key="run_batch_analysis"):
                # If this file was already analyzed, keep showing only its own saved results.
                saved = st.session_state.get("jobsafe_last_batch_results")
                if saved is not None and st.session_state.get("jobsafe_batch_file_signature") == signature:
                    st.subheader("Previous Analysis Results for This File")
                    st.dataframe(saved, width="stretch", hide_index=True)
                    st.download_button("Download Results CSV", saved.to_csv(index=False),
                                       "batch_analysis_results.csv", "text/csv", key="download_saved_batch_results")
                return

            label_col = next((c for c in df.columns if str(c).strip().lower() in
                              {"fraudulent", "is_fake", "fake", "label", "target", "class"}), None)
            input_df = df.drop(columns=[label_col]) if label_col else df.copy()
            results = []
            with st.spinner("Analyzing the current CSV file..."):
                for row_number, (_, row) in enumerate(input_df.iterrows()):
                    job_data = row.where(pd.notna(row), None).to_dict()
                    if model_type == "ensemble":
                        raw = self.predictor.ensemble_predict(job_data, threshold=threshold)
                        fake_probability = float(raw["ensemble_probability"])
                        is_fake = bool(fake_probability >= threshold)
                        results.append({
                            "row": row_number + 1,
                            "job_id": job_data.get("job_id", row_number),
                            "title": job_data.get("title", f"Job {row_number + 1}"),
                            "prediction": int(is_fake),
                            "probability": fake_probability,
                            "is_fake": is_fake,
                            "confidence": float(fake_probability if is_fake else 1 - fake_probability),
                            "model_agreement": raw.get("model_agreement", None),
                            "individual_probabilities": str(raw.get("individual_probabilities", {}))
                        })
                    else:
                        raw = self.predictor.predict_single(model_type, job_data, threshold=threshold)
                        results.append({
                            "row": row_number + 1,
                            "job_id": job_data.get("job_id", row_number),
                            "title": job_data.get("title", f"Job {row_number + 1}"),
                            "prediction": int(raw["is_fake"]),
                            "probability": float(raw["probability"]),
                            "is_fake": bool(raw["is_fake"]),
                            "confidence": float(raw["confidence"])
                        })

            results_df = pd.DataFrame(results)
            if label_col:
                actual = pd.to_numeric(df[label_col], errors="coerce")
                results_df["actual_label"] = actual.values
                results_df["correct"] = [
                    (int(a) == int(p)) if pd.notna(a) and a in (0, 1) else None
                    for a, p in zip(actual, results_df["prediction"])
                ]

            st.session_state["jobsafe_last_batch_results"] = results_df

            # Add this batch's predictions to dashboard/history exactly once.
            # Previously batch results were displayed on this page only, while the
            # dashboard read jobsafe_history (single-job predictions only).
            batch_history_key = f"{signature}:{model_type}"
            saved_batch_keys = st.session_state.setdefault("jobsafe_saved_batch_history_keys", set())
            if batch_history_key not in saved_batch_keys:
                history = st.session_state.setdefault("jobsafe_history", [])
                batch_history_rows = []
                for _, batch_row in results_df.iterrows():
                    is_fake = bool(batch_row.get("is_fake", False))
                    title = batch_row.get("title")
                    if pd.isna(title) or not str(title).strip():
                        title = f"Job {int(batch_row.get('row', len(batch_history_rows) + 1))}"
                    probability = float(batch_row.get("probability", 0.0))
                    confidence = float(batch_row.get("confidence", probability if is_fake else 1.0 - probability))
                    batch_history_rows.append({
                        "Model": "ENSEMBLE" if model_type == "ensemble" else str(model_type).replace("_", " ").upper(),
                        "Job Title": str(title),
                        "Result": "FAKE" if is_fake else "GENUINE",
                        "Confidence": f"{confidence:.1%}",
                        "is_fake": is_fake,
                        "Source": f"Batch: {uploaded_file.name}",
                    })
                # Insert newest batch rows at the top while preserving existing entries.
                history[0:0] = batch_history_rows
                saved_batch_keys.add(batch_history_key)
                st.session_state["jobsafe_saved_batch_history_keys"] = saved_batch_keys

            st.subheader("Analysis Summary")
            c1, c2, c3 = st.columns(3)
            fake_count = int(results_df["is_fake"].sum())
            c1.metric("Total Jobs", len(results_df))
            c2.metric("Predicted Fake", fake_count)
            c3.metric("Predicted Genuine", len(results_df) - fake_count)

            if label_col:
                y_true = pd.to_numeric(df[label_col], errors="coerce")
                valid = y_true.isin([0, 1])
                if valid.any():
                    y_true_valid = y_true[valid].astype(int).to_numpy()
                    y_pred_valid = results_df.loc[valid.to_numpy(), "prediction"].astype(int).to_numpy()
                    st.subheader("Evaluation Against Current CSV Labels")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Accuracy", f"{accuracy_score(y_true_valid, y_pred_valid):.3f}")
                    m2.metric("Precision (Fake)", f"{precision_score(y_true_valid, y_pred_valid, zero_division=0):.3f}")
                    m3.metric("Recall (Fake)", f"{recall_score(y_true_valid, y_pred_valid, zero_division=0):.3f}")
                    m4.metric("F1 (Fake)", f"{f1_score(y_true_valid, y_pred_valid, zero_division=0):.3f}")
                    cm = confusion_matrix(y_true_valid, y_pred_valid, labels=[0, 1])
                    st.write("Confusion matrix — rows are actual [Genuine, Fake], columns are predicted [Genuine, Fake].")
                    st.dataframe(pd.DataFrame(cm, index=["Actual Genuine", "Actual Fake"],
                                              columns=["Predicted Genuine", "Predicted Fake"]),
                                 width="stretch")
                    st.caption("These metrics describe only the currently uploaded CSV.")
                else:
                    st.warning(f"Label column '{label_col}' was found, but it contains no valid 0/1 labels.")
            else:
                st.info("No label column found. Predictions are shown, but accuracy/precision/recall cannot be calculated without actual labels.")

            st.subheader("Detailed Results — Current File Only")
            st.dataframe(results_df, width="stretch", hide_index=True)
            st.download_button("Download Results CSV", results_df.to_csv(index=False),
                               "batch_analysis_results.csv", "text/csv", key="download_current_batch_results")
        except Exception as exc:
            st.error(f"Error processing file: {exc}")

    @staticmethod
    def _label_counts(df):
        """Return (genuine, fake, labelled_rows, label_column) for a dataset."""
        candidates = ["fraudulent", "is_fake", "fake", "label", "target", "class"]
        lookup = {str(col).strip().lower(): col for col in df.columns}
        label_col = next((lookup[name] for name in candidates if name in lookup), None)
        if label_col is None:
            return 0, 0, 0, None

        values = df[label_col]
        # Support numeric 0/1 labels and common textual labels.
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.notna().any():
            genuine = int((numeric == 0).sum())
            fake = int((numeric == 1).sum())
            labelled = int(numeric.isin([0, 1]).sum())
            return genuine, fake, labelled, str(label_col)

        normalized = values.astype(str).str.strip().str.lower()
        genuine = int(normalized.isin(["genuine", "real", "legitimate", "legit", "0"]).sum())
        fake = int(normalized.isin(["fake", "fraudulent", "fraud", "1"]).sum())
        return genuine, fake, genuine + fake, str(label_col)

    @classmethod
    def _dataset_summary(cls, datasets):
        total = genuine = fake = labelled = 0
        for item in datasets:
            df = item["data"]
            total += len(df)
            g, f, n, _ = cls._label_counts(df)
            genuine += g
            fake += f
            labelled += n
        return {"total": total, "genuine": genuine, "fake": fake, "labelled": labelled}

    def about_page(self):
        """Dataset page: keep only the latest uploaded CSV and show all its records."""
        import hashlib

        st.header("📁 Dataset Management")
        st.write("Upload one CSV file. Every new upload replaces the previous file and its displayed dataset summary.")

        uploaded_file = st.file_uploader(
            "Upload the current dataset CSV",
            type=["csv"],
            accept_multiple_files=False,
            key="jobsafe_dataset_uploader",
            help="Only the latest uploaded CSV is retained in this session. A label column such as fraudulent may contain 0 = genuine and 1 = fake."
        )

        if uploaded_file is not None:
            try:
                file_bytes = uploaded_file.getvalue()
                signature = hashlib.sha256(file_bytes).hexdigest()
                if signature != st.session_state.get("jobsafe_dataset_file_signature"):
                    # Replace, rather than append to, the previous dataset.
                    st.session_state["jobsafe_uploaded_datasets"] = []
                    st.session_state.pop("jobsafe_last_batch_results", None)
                    st.session_state["jobsafe_batch_source_df"] = None
                    st.session_state.pop("jobsafe_batch_file_signature", None)
                    st.session_state.pop("jobsafe_batch_file_name", None)
                    st.session_state["batch_analysis_csv"] = None
                    st.session_state["jobsafe_dataset_file_signature"] = signature
                    st.session_state["jobsafe_dataset_file_name"] = uploaded_file.name
                df = pd.read_csv(pd.io.common.BytesIO(file_bytes))
                if df.empty:
                    st.warning("The uploaded CSV is empty.")
                    st.session_state["jobsafe_uploaded_datasets"] = []
                    return
                st.session_state["jobsafe_uploaded_datasets"] = [{"name": uploaded_file.name, "data": df.copy()}]
            except Exception as exc:
                st.error(f"Could not read {uploaded_file.name}: {exc}")
                st.session_state["jobsafe_uploaded_datasets"] = []


        datasets = st.session_state.get("jobsafe_uploaded_datasets", [])
        if not datasets:
            st.info("No dataset files uploaded yet. Upload one or more CSV files above.")
            return

        summary = self._dataset_summary(datasets)
        st.subheader("Uploaded Dataset Summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Files Uploaded", len(datasets))
        m2.metric("Total Records", f"{summary['total']:,}")
        m3.metric("Genuine Labels (0)", f"{summary['genuine']:,}")
        m4.metric("Fake Labels (1)", f"{summary['fake']:,}")
        if summary["labelled"] == 0:
            st.warning("No recognized 0/1 label values found. Add a label column (fraudulent, is_fake, fake, label, target, or class) to calculate genuine/fake distribution.")
        elif summary["labelled"] < summary["total"]:
            st.info(f"{summary['labelled']:,} of {summary['total']:,} rows have recognized genuine/fake labels. Unlabelled or other label values are excluded from the label counts.")

        rows = []
        for item in datasets:
            g, f, n, label_col = self._label_counts(item["data"])
            rows.append({
                "File": item["name"],
                "Total Records": len(item["data"]),
                "Genuine (0)": g,
                "Fake (1)": f,
                "Label Column": label_col or "Not found"
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        st.subheader(f"Current File Data — {datasets[0]['name']}")
        st.caption("Showing all rows and columns from the latest uploaded CSV. Previous uploaded dataset contents are replaced.")
        st.dataframe(datasets[0]["data"], width="stretch", hide_index=True)

        if st.button("Clear current dataset", type="secondary", key="clear_current_dataset"):
            st.session_state.pop("jobsafe_uploaded_datasets", None)
            st.session_state.pop("jobsafe_dataset_file_signature", None)
            st.session_state.pop("jobsafe_dataset_file_name", None)
            st.session_state.pop("jobsafe_last_batch_results", None)
            st.session_state.pop("jobsafe_batch_source_df", None)
            st.session_state["jobsafe_dataset_uploader"] = None
            st.rerun()


def main():
    """Create and run the Streamlit application."""
    app = FakeJobDetectionApp()
    app.main_page()


if __name__ == "__main__":
    main() 