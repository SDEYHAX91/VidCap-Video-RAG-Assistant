"""Login and sign-up page."""

import hashlib
import hmac
import os
import re

import streamlit as st

from core.turso_store import create_user, get_user, initialize_database


def _hash(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1).hex()


def _verify(password: str, stored: str) -> bool:
    salt, digest = stored.split("$")
    return hmac.compare_digest(_hash(password, bytes.fromhex(salt)), digest)


def _sign_in(email: str, name: str) -> None:
    st.session_state.user = {"email": email, "name": name}
    st.rerun()


def require_login() -> dict:
    """Return the signed-in user, or show the login page and stop the app."""
    if "user" in st.session_state:
        if st.session_state.pop("just_signed_up", False):
            st.success("✅ You have signed up successfully! Your account is ready.")
        return st.session_state.user

    try:
        initialize_database()
    except Exception as exc:
        st.error(f"Could not connect to Turso: {exc}")
        st.stop()

    st.markdown('<div class="hero-title center">VidCap - Video RAG Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub center">Sign in to continue</div>', unsafe_allow_html=True)

    _, middle, _ = st.columns([1, 1.4, 1])
    with middle:
        login_tab, signup_tab = st.tabs(["Log in", "Sign up"])

        with login_tab, st.form("login_form"):
            email = st.text_input("Email").strip().lower()
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", use_container_width=True):
                user = get_user(email)
                if user and user["password_hash"] and _verify(password, user["password_hash"]):
                    _sign_in(email, user["name"])
                st.error("Incorrect email or password.")

        with signup_tab, st.form("signup_form"):
            name = st.text_input("Full name").strip()
            new_email = st.text_input("Email", key="signup_email").strip().lower()
            new_password = st.text_input("Password", type="password", key="signup_password",
                                         help="At least 8 characters")
            confirm = st.text_input("Confirm password", type="password")
            if st.form_submit_button("Create account", use_container_width=True):
                if not name:
                    st.error("Enter your name.")
                elif not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", new_email):
                    st.error("Enter a valid email address.")
                elif len(new_password) < 8:
                    st.error("Password must be at least 8 characters.")
                elif new_password != confirm:
                    st.error("Passwords do not match.")
                else:
                    salt = os.urandom(16)
                    stored = f"{salt.hex()}${_hash(new_password, salt)}"
                    if create_user(new_email, name, stored):
                        st.session_state.just_signed_up = True
                        _sign_in(new_email, name)
                    st.error("An account with this email already exists.")

    st.stop()
