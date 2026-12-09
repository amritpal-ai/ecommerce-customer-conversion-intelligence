"""Look and feel: CSS, reusable HTML components and Plotly styling."""

import html

import streamlit as st

PRIMARY = "#5B8DEF"
ACCENT = "#2DD4BF"
WARN = "#F59E0B"
DANGER = "#F87171"
MUTED = "#4B5568"
PALETTE = [PRIMARY, ACCENT, WARN, "#A78BFA", "#F472B6"]
VALUE_COLORS = {"Standard value": MUTED, "High value": ACCENT}

_CSS = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton {display: none;}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1240px;}

.hero {padding: 28px 32px; border-radius: 18px; margin-bottom: 14px;
  background: linear-gradient(135deg, rgba(91,141,239,.24), rgba(45,212,191,.10) 60%, rgba(14,17,23,0));
  border: 1px solid rgba(255,255,255,.09);}
.hero .eyebrow {font-size: .72rem; letter-spacing: .16em; font-weight: 700; color: #5B8DEF; margin-bottom: 6px;}
.hero h1 {font-size: 2.15rem; font-weight: 800; margin: 0 0 6px 0; padding: 0; line-height: 1.15;}
.hero p {margin: 0 0 14px 0; opacity: .75; font-size: 1rem; max-width: 780px;}
.chip {display: inline-block; padding: 4px 12px; margin: 0 8px 4px 0; border-radius: 999px;
  font-size: .78rem; background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.09);}

.kpi {padding: 16px 18px; border-radius: 14px; min-height: 112px;
  background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.09);}
.kpi.small {min-height: 84px; padding: 12px 16px;}
.kpi-label {font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; opacity: .65; font-weight: 600;}
.kpi-value {font-size: 1.85rem; font-weight: 750; line-height: 1.25; margin-top: 2px;}
.kpi.small .kpi-value {font-size: 1.1rem; font-weight: 650;}
.kpi-sub {font-size: .8rem; opacity: .7; margin-top: 2px;}
.kpi-sub.good {color: #34D399; opacity: 1;}
.kpi-sub.bad {color: #F87171; opacity: 1;}

.insight {padding: 16px 18px; border-radius: 14px; min-height: 140px;
  background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.09);}
.insight .title {font-weight: 700; margin-bottom: 6px; font-size: .95rem;}
.insight .body {opacity: .8; font-size: .88rem; line-height: 1.5;}

.callout {padding: 12px 16px; border-radius: 12px; font-size: .9rem; line-height: 1.5;
  border-left: 4px solid #5B8DEF; background: rgba(91,141,239,.10); margin: 10px 0;}
.callout.good {border-left-color: #2DD4BF; background: rgba(45,212,191,.10);}
.callout.warn {border-left-color: #F59E0B; background: rgba(245,158,11,.10);}
.callout.bad {border-left-color: #F87171; background: rgba(248,113,113,.10);}

.pill {display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .74rem; font-weight: 700; margin-right: 6px;}
.pill.good {background: rgba(52,211,153,.16); color: #34D399;}
.pill.bad {background: rgba(248,113,113,.16); color: #F87171;}
.pill.neutral {background: rgba(255,255,255,.08); color: #C9D1E0;}

.dscard {padding: 18px 20px; border-radius: 16px; min-height: 196px; margin-bottom: 8px;
  background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.09);}
.dscard .dname {font-size: 1.05rem; font-weight: 750; margin-bottom: 6px;}
.dscard .ddesc {opacity: .72; font-size: .86rem; line-height: 1.5; margin-bottom: 12px; min-height: 64px;}
.dscard .dmeta {font-size: .78rem; opacity: .65; margin-top: 8px;}

.brand {font-weight: 800; font-size: 1.05rem; letter-spacing: .01em; margin-bottom: 4px;}

.ctitle {font-weight: 700; font-size: 1rem; margin-bottom: 0;}
.csub {opacity: .6; font-size: .8rem; margin-bottom: 6px;}
.footer {opacity: .5; font-size: .78rem; text-align: center; margin-top: 36px;}

.stTabs [data-baseweb="tab-list"] {gap: 4px; border-bottom: 1px solid rgba(255,255,255,.09);}
.stTabs [data-baseweb="tab"] {height: 48px; padding: 0 20px; font-weight: 600;}
</style>
"""


def esc(value) -> str:
    return html.escape(str(value))


def _render(markup: str):
    # Collapse indentation / blank lines so Markdown never treats the HTML as a code block.
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def inject_css():
    _render(_CSS)


def spacer(px: int = 12):
    _render(f'<div style="height:{px}px"></div>')


def hero(title: str, subtitle: str, chips, eyebrow: str = "CUSTOMER CONVERSION INTELLIGENCE"):
    chip_html = "".join(f'<span class="chip">{esc(c)}</span>' for c in chips if c)
    _render(
        f"""<div class="hero">
        <div class="eyebrow">{esc(eyebrow)}</div>
        <h1>{esc(title)}</h1>
        <p>{esc(subtitle)}</p>
        {chip_html}
        </div>"""
    )


def kpi(label, value, sub=None, tone=None, small=False):
    tone_class = f" {tone}" if tone else ""
    sub_html = f'<div class="kpi-sub{tone_class}">{esc(sub)}</div>' if sub else ""
    size = " small" if small else ""
    _render(
        f"""<div class="kpi{size}">
        <div class="kpi-label">{esc(label)}</div>
        <div class="kpi-value">{esc(value)}</div>
        {sub_html}
        </div>"""
    )


def insight(icon: str, title: str, body_html: str):
    _render(
        f"""<div class="insight">
        <div class="title">{icon} {esc(title)}</div>
        <div class="body">{body_html}</div>
        </div>"""
    )


def callout(body_html: str, tone: str = "info"):
    cls = "" if tone == "info" else f" {tone}"
    _render(f'<div class="callout{cls}">{body_html}</div>')


def pill(text: str, tone: str = "neutral") -> str:
    return f'<span class="pill {tone}">{esc(text)}</span>'


def pills(*items):
    """items: (text, tone) pairs rendered in one row."""
    _render("".join(pill(t, tone) for t, tone in items))


def chart_title(title: str, sub: str = ""):
    sub_html = f'<div class="csub">{esc(sub)}</div>' if sub else ""
    _render(f'<div class="ctitle">{esc(title)}</div>{sub_html}')


def brand(text: str):
    _render(f'<div class="brand">{esc(text)}</div>')


def dataset_card(name: str, description: str, rows: int, synthetic: bool):
    tag = pill("Synthetic sample", "neutral") if synthetic else pill("Project data", "good")
    _render(
        f"""<div class="dscard">
        <div class="dname">{esc(name)}</div>
        <div class="ddesc">{esc(description)}</div>
        {tag}
        <div class="dmeta">{rows:,} customers</div>
        </div>"""
    )


def footer(text: str):
    _render(f'<div class="footer">{esc(text)}</div>')


def style_fig(fig, height: int = 330, legend: bool = True):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13, color="#C9D1E0"),
        margin=dict(l=8, r=8, t=24, b=8),
        height=height,
        colorway=PALETTE,
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zeroline=False)
    return fig
