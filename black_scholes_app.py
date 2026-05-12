import streamlit as st
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

st.set_page_config(page_title="Black-Scholes מחשבון אופציות", layout="centered")

st.title("מחשבון תמחור אופציות — Black-Scholes")
st.markdown("מודל **Black-Scholes-Merton** עם תמיכה בדיבידנדים רציפים")

st.divider()

col1, col2 = st.columns(2)

with col1:
    S = st.number_input("מחיר נכס בסיס (S)", min_value=0.01, value=100.0, step=1.0)
    K = st.number_input("מחיר מימוש (K)", min_value=0.01, value=100.0, step=1.0)
    T = st.number_input("זמן לפקיעה — שנים (T)", min_value=0.01, value=1.0, step=0.05)

with col2:
    sigma = st.number_input("תנודתיות שנתית — % (σ)", min_value=0.1, value=20.0, step=0.5) / 100
    r = st.number_input("ריבית חסרת סיכון — % (r)", min_value=0.0, value=5.0, step=0.1) / 100
    q = st.number_input("תשואת דיבידנד רציפה — % (q)", min_value=0.0, value=0.0, step=0.1) / 100

st.divider()

def bs(S, K, T, r, q, sigma):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    put  = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    delta_c = np.exp(-q * T) * norm.cdf(d1)
    delta_p = -np.exp(-q * T) * norm.cdf(-d1)
    gamma   = np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))
    theta_c = (-S * norm.pdf(d1) * sigma * np.exp(-q * T) / (2 * np.sqrt(T))
               - r * K * np.exp(-r * T) * norm.cdf(d2)
               + q * S * np.exp(-q * T) * norm.cdf(d1)) / 365
    theta_p = (-S * norm.pdf(d1) * sigma * np.exp(-q * T) / (2 * np.sqrt(T))
               + r * K * np.exp(-r * T) * norm.cdf(-d2)
               - q * S * np.exp(-q * T) * norm.cdf(-d1)) / 365
    vega  = S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T) * 0.01
    rho_c = K * T * np.exp(-r * T) * norm.cdf(d2) * 0.01
    rho_p = -K * T * np.exp(-r * T) * norm.cdf(-d2) * 0.01
    return dict(call=call, put=put,
                delta_c=delta_c, delta_p=delta_p,
                gamma=gamma,
                theta_c=theta_c, theta_p=theta_p,
                vega=vega,
                rho_c=rho_c, rho_p=rho_p)

res = bs(S, K, T, r, q, sigma)

st.subheader("מחירי האופציות")
c1, c2 = st.columns(2)
c1.metric("Call", f"${res['call']:.4f}")
c2.metric("Put",  f"${res['put']:.4f}")

st.subheader("Greeks")

g1, g2, g3, g4, g5 = st.columns(5)
g1.metric("Delta Call", f"{res['delta_c']:.4f}")
g1.metric("Delta Put",  f"{res['delta_p']:.4f}")
g2.metric("Gamma", f"{res['gamma']:.4f}")
g3.metric("Theta Call/יום", f"{res['theta_c']:.4f}")
g3.metric("Theta Put/יום",  f"{res['theta_p']:.4f}")
g4.metric("Vega / 1%", f"{res['vega']:.4f}")
g5.metric("Rho Call / 1%", f"{res['rho_c']:.4f}")
g5.metric("Rho Put / 1%",  f"{res['rho_p']:.4f}")

st.divider()
st.subheader("פרופיל מחיר לפי מחיר נכס בסיס")

s_range = np.linspace(max(0.5, S * 0.3), S * 2.0, 200)
calls = [bs(sv, K, T, r, q, sigma)["call"] for sv in s_range]
puts  = [bs(sv, K, T, r, q, sigma)["put"]  for sv in s_range]

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(s_range, calls, label="Call", color="#185FA5", linewidth=2)
ax.plot(s_range, puts,  label="Put",  color="#993556", linewidth=2, linestyle="--")
ax.axvline(S, color="gray", linestyle=":", linewidth=1, label=f"S = {S}")
ax.axvline(K, color="orange", linestyle=":", linewidth=1, label=f"K = {K}")
ax.set_xlabel("מחיר נכס בסיס")
ax.set_ylabel("מחיר אופציה")
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.2f"))
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
st.pyplot(fig)

st.divider()
st.caption("מבוסס על מודל Black-Scholes-Merton | ריבית ודיבידנד רציפים | לא ייעוץ פיננסי")
