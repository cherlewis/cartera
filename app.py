"""Seguimiento de cartera de acciones (Streamlit).

Ejecutar:  streamlit run app.py
Los datos se guardan en transacciones.csv junto a este archivo.
"""
import re
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

DATA_FILE = Path(__file__).with_name("transacciones.csv")
COLS = ["fecha", "ticker", "tipo", "cantidad", "precio", "comisiones"]
TIPOS = ["Compra", "Venta", "Dividendo"]
TIPO_MAP = {"c": "Compra", "b": "Compra", "v": "Venta", "s": "Venta", "d": "Dividendo"}

st.set_page_config(page_title="Mi cartera", page_icon="📈", layout="wide")


# ---------- Datos ----------
def a_numero(s: pd.Series) -> pd.Series:
    """Convierte texto con formato español (1.234,56) o inglés a número."""
    if s.dtype == object:
        s = s.astype(str).str.replace(r"[€$\s]", "", regex=True)
        con_coma = s.str.contains(",")
        s = s.where(~con_coma, s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    return pd.to_numeric(s, errors="coerce")


def normalizar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fecha"] = pd.to_datetime(df["fecha"], dayfirst=True, errors="coerce").dt.normalize()
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df["tipo"] = df["tipo"].astype(str).str.strip().str[:1].str.lower().map(TIPO_MAP)
    for c in ["cantidad", "precio", "comisiones"]:
        df[c] = a_numero(df[c])
    df["comisiones"] = df["comisiones"].fillna(0.0)
    df = df.dropna(subset=["fecha", "ticker", "tipo", "cantidad", "precio"])
    return df[COLS].sort_values("fecha").reset_index(drop=True)


def cargar() -> pd.DataFrame:
    if DATA_FILE.exists():
        return normalizar(pd.read_csv(DATA_FILE))
    return pd.DataFrame(columns=COLS)


def guardar(df: pd.DataFrame) -> None:
    df.to_csv(DATA_FILE, index=False)
    st.session_state.tx = df


if "tx" not in st.session_state:
    st.session_state.tx = cargar()


# ---------- Cálculos ----------
def posiciones(tx: pd.DataFrame) -> pd.DataFrame:
    """Posiciones abiertas con precio medio ponderado y resultado realizado."""
    filas = []
    ops = tx[tx.tipo.isin(["Compra", "Venta"])].sort_values("fecha")
    for t, g in ops.groupby("ticker"):
        qty = coste = realizado = 0.0
        for r in g.itertuples():
            if r.tipo == "Compra":
                qty += r.cantidad
                coste += r.cantidad * r.precio + r.comisiones
            elif qty > 0:
                medio = coste / qty
                realizado += r.cantidad * (r.precio - medio) - r.comisiones
                coste -= medio * r.cantidad
                qty -= r.cantidad
        filas.append({"ticker": t, "cantidad": qty, "coste": coste, "realizado": realizado})
    return pd.DataFrame(filas, columns=["ticker", "cantidad", "coste", "realizado"])


@st.cache_data(ttl=900, show_spinner=False)
def precios_actuales(tickers: tuple) -> dict:
    out = {}
    for t in tickers:
        try:
            h = yf.Ticker(t).history(period="5d")["Close"].dropna()
            out[t] = float(h.iloc[-1]) if len(h) else None
        except Exception:
            out[t] = None
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def historico(tickers: tuple, inicio: str) -> pd.DataFrame:
    data = yf.download(list(tickers), start=inicio, auto_adjust=True, progress=False)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(tickers[0])
    data.index = pd.to_datetime(data.index).tz_localize(None)
    return data.ffill()


def evolucion(tx: pd.DataFrame) -> pd.Series:
    ops = tx[tx.tipo.isin(["Compra", "Venta"])]
    precios = historico(tuple(sorted(ops.ticker.unique())), str(ops.fecha.min().date()))
    delta = (
        ops.assign(d=ops.cantidad.where(ops.tipo == "Compra", -ops.cantidad))
        .groupby(["fecha", "ticker"]).d.sum().unstack(fill_value=0)
    )
    idx = delta.index.union(precios.index)
    qty = delta.reindex(idx, fill_value=0).cumsum().reindex(precios.index)
    qty = qty.reindex(columns=precios.columns, fill_value=0)
    return (qty * precios).sum(axis=1)


# ---------- Importación ----------
LINEA_PDF = re.compile(
    r"(?P<fecha>\d{2}/\d{2}/\d{4}).*?(?P<tipo>compra|venta)\b.*?"
    r"(?P<isin>[A-Z]{2}[A-Z0-9]{9}\d)(?P<resto>.*)", re.I)
NUM = re.compile(r"\d{1,3}(?:\.\d{3})*,\d+|\d+(?:\.\d+)?")


def parsear_pdf(archivo) -> pd.DataFrame:
    """Parser EXPERIMENTAL: busca líneas con fecha, compra/venta, ISIN y dos números
    (cantidad y precio). Hay que adaptarlo al formato real del extracto."""
    import pdfplumber

    filas = []
    with pdfplumber.open(archivo) as pdf:
        for pagina in pdf.pages:
            for linea in (pagina.extract_text() or "").splitlines():
                m = LINEA_PDF.search(linea)
                nums = NUM.findall(m.group("resto")) if m else []
                if m and len(nums) >= 2:
                    filas.append({"fecha": m.group("fecha"), "ticker": m.group("isin"),
                                  "tipo": m.group("tipo"), "cantidad": nums[0],
                                  "precio": nums[1], "comisiones": 0})
    return pd.DataFrame(filas, columns=COLS)


def confirmar(df: pd.DataFrame, clave: str) -> None:
    ok = normalizar(df)
    st.caption(f"{len(ok)} operaciones válidas de {len(df)} filas.")
    if st.button("Añadir a mi cartera", key=clave, disabled=ok.empty):
        guardar(normalizar(pd.concat([st.session_state.tx, ok]).drop_duplicates()))
        st.success("Operaciones añadidas.")
        st.rerun()


# ---------- Interfaz ----------
st.title("📈 Mi cartera")
tab_res, tab_ops, tab_imp = st.tabs(["Resumen", "Operaciones", "Importar"])
tx = st.session_state.tx

with tab_res:
    if tx.empty:
        st.info("Aún no hay operaciones. Añádelas en la pestaña Operaciones o impórtalas.")
    else:
        pos = posiciones(tx)
        abiertas = pos[pos.cantidad > 1e-9].copy()
        d = tx[tx.tipo == "Dividendo"]
        divs = (d.cantidad * d.precio - d.comisiones).groupby(d.ticker).sum()

        with st.spinner("Obteniendo precios..."):
            precios = precios_actuales(tuple(abiertas.ticker))
        abiertas["precio_medio"] = abiertas.coste / abiertas.cantidad
        abiertas["precio_actual"] = abiertas.ticker.map(precios)
        abiertas["valor"] = abiertas.cantidad * abiertas.precio_actual
        abiertas["pl"] = abiertas.valor - abiertas.coste
        abiertas["pl_pct"] = abiertas.pl / abiertas.coste * 100
        abiertas["dividendos"] = abiertas.ticker.map(divs).fillna(0)

        c = st.columns(4)
        c[0].metric("Valor actual", f"{abiertas.valor.sum():,.2f} €")
        c[1].metric("Invertido", f"{abiertas.coste.sum():,.2f} €")
        c[2].metric("P/L latente", f"{abiertas.pl.sum():,.2f} €")
        c[3].metric("Realizado + dividendos", f"{pos.realizado.sum() + divs.sum():,.2f} €")

        if abiertas.precio_actual.isna().any():
            st.warning("Sin precio para: " + ", ".join(abiertas[abiertas.precio_actual.isna()].ticker)
                       + ". Revisa el ticker (p. ej. acciones españolas llevan .MC: SAN.MC).")

        st.dataframe(
            abiertas[["ticker", "cantidad", "precio_medio", "precio_actual", "valor", "pl", "pl_pct", "dividendos"]],
            hide_index=True, use_container_width=True,
            column_config={k: st.column_config.NumberColumn(format="%.2f")
                           for k in ["cantidad", "precio_medio", "precio_actual", "valor", "pl", "pl_pct", "dividendos"]},
        )

        g1, g2 = st.columns(2)
        con_valor = abiertas.dropna(subset=["valor"])
        if not con_valor.empty:
            g1.plotly_chart(px.pie(con_valor, names="ticker", values="valor", title="Reparto"),
                            use_container_width=True)
            g2.plotly_chart(px.bar(con_valor, x="ticker", y="pl", title="P/L latente por posición (€)"),
                            use_container_width=True)
        try:
            serie = evolucion(tx)
            st.plotly_chart(px.line(serie, title="Valor de la cartera a lo largo del tiempo (€)")
                            .update_layout(showlegend=False), use_container_width=True)
        except Exception as e:
            st.caption(f"No se pudo calcular la evolución: {e}")
        st.caption("Precio medio ponderado, sin tener en cuenta divisas ni la regla FIFO fiscal.")

with tab_ops:
    with st.form("nueva", clear_on_submit=True):
        c = st.columns(6)
        f = c[0].date_input("Fecha", date.today())
        t = c[1].text_input("Ticker", placeholder="SAN.MC")
        tp = c[2].selectbox("Tipo", TIPOS)
        q = c[3].number_input("Cantidad", min_value=0.0, step=1.0, format="%.4f")
        p = c[4].number_input("Precio", min_value=0.0, step=0.01, format="%.4f")
        co = c[5].number_input("Comisiones", min_value=0.0, step=0.01)
        if st.form_submit_button("Añadir") and t and q > 0:
            nueva = pd.DataFrame([[f, t, tp, q, p, co]], columns=COLS)
            guardar(normalizar(pd.concat([tx, nueva])))
            st.rerun()
    st.caption("Para dividendos: cantidad = nº de acciones, precio = dividendo por acción.")
    editado = st.data_editor(tx, num_rows="dynamic", use_container_width=True, key="editor",
                             column_config={"tipo": st.column_config.SelectboxColumn(options=TIPOS)})
    if st.button("Guardar cambios"):
        guardar(normalizar(editado))
        st.rerun()

with tab_imp:
    origen = st.radio("Origen", ["CSV / Excel", "Extracto del broker (PDF)"], horizontal=True)
    if origen == "CSV / Excel":
        f = st.file_uploader("Archivo", type=["csv", "xlsx", "xls"])
        if f:
            df = (pd.read_excel(f) if f.name.lower().endswith(("xlsx", "xls"))
                  else pd.read_csv(f, sep=None, engine="python"))
            st.dataframe(df.head(), use_container_width=True)
            opciones = ["—"] + list(df.columns)
            cols = st.columns(3)
            mapa = {}
            for i, col in enumerate(COLS):
                ini = opciones.index(col) if col in opciones else 0
                mapa[col] = cols[i % 3].selectbox(f"Columna para «{col}»", opciones, index=ini)
            if all(mapa[c] != "—" for c in COLS[:5]):
                datos = pd.DataFrame({c: (df[mapa[c]] if mapa[c] != "—" else 0) for c in COLS})
                confirmar(datos, "imp_tabla")
            else:
                st.info("Asigna al menos fecha, ticker, tipo, cantidad y precio.")
    else:
        f = st.file_uploader("Extracto PDF", type=["pdf"])
        if f:
            df = parsear_pdf(f)
            if df.empty:
                st.warning("No se encontraron operaciones con el formato esperado. "
                           "Hay que adaptar parsear_pdf() a tu extracto.")
            else:
                st.caption("Revisa y corrige los datos (sobre todo el ticker, que aquí es el ISIN).")
                confirmar(st.data_editor(df, num_rows="dynamic", use_container_width=True), "imp_pdf")
