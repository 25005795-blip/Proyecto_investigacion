"""Póster científico 120 x 90 cm (horizontal) — ROP dinámico Olist, etapa 2."""
import sys
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Cm, Pt

OUT = sys.argv[1]
DARK, BLUE, ORANGE, INK, MUTED = "14213D", "2A78D6", "D9531E", "1F2933", "5B6470"
TINT, TINT_B, TINT_O, WHITE, GRID = "F2F5F9", "E8F1FC", "FCEDE6", "FFFFFF", "D9DDE3"
HEAD, BODY = "Cambria", "Calibri"
rgb = lambda h: RGBColor.from_string(h)

prs = Presentation()
prs.slide_width, prs.slide_height = Cm(120), Cm(90)
s = prs.slides.add_slide(prs.slide_layouts[6])
bg = s.background.fill; bg.solid(); bg.fore_color.rgb = rgb(WHITE)


def rect(x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, name=None):
    r = s.shapes.add_shape(shape, Cm(x), Cm(y), Cm(w), Cm(h))
    r.fill.solid(); r.fill.fore_color.rgb = rgb(fill); r.line.fill.background(); r.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        r.adjustments[0] = 0.04
    if name:
        r.name = name
    return r


def text(x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, margin=0, name=None):
    """paras: lista de párrafos; cada párrafo = lista de runs (texto, dict de formato) o dict con 'runs' y opciones."""
    tb = s.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    if name:
        tb.name = name
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Cm(margin)
    for i, p in enumerate(paras):
        if isinstance(p, list):
            p = {"runs": p}
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = p.get("align", PP_ALIGN.LEFT)
        par.space_after = Pt(p.get("after", 10))
        par.line_spacing = p.get("ls", 1.05)
        if p.get("bullet"):
            pPr = par._p.get_or_add_pPr()
            pPr.set("marL", str(int(Cm(0.9)))); pPr.set("indent", str(-int(Cm(0.9))))
            from pptx.oxml.ns import qn
            from lxml import etree
            bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•")
        for t, f in p["runs"]:
            r = par.add_run(); r.text = t
            r.font.name = f.get("font", BODY); r.font.size = Pt(f.get("size", 27))
            r.font.bold = f.get("bold", False); r.font.italic = f.get("italic", False)
            r.font.color.rgb = rgb(f.get("color", INK))
    return tb


def R(t, **f):
    return (t.replace(" %", " %"), f)


def encabezado_col(x, y, w, n, titulo):
    c = rect(x, y, 2.6, 2.6, DARK, MSO_SHAPE.OVAL, name=f"num_{n}")
    tf = c.text_frame; tf.margin_left = tf.margin_right = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = str(n)
    r.font.size = Pt(40); r.font.bold = True; r.font.name = HEAD; r.font.color.rgb = rgb(WHITE)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    text(x + 3.3, y, w - 3.3, 2.6, [[R(titulo, font=HEAD, size=46, bold=True, color=DARK)]], anchor=MSO_ANCHOR.MIDDLE)


def tarjeta(x, y, w, h, titulo, paras, fill=TINT, color_tit=DARK, name=None):
    rect(x, y, w, h, fill, MSO_SHAPE.ROUNDED_RECTANGLE, name=name)
    cuerpo = [[R(titulo, font=HEAD, size=33, bold=True, color=color_tit)]] if titulo else []
    text(x + 1.0, y + 0.8, w - 2.0, h - 1.4, cuerpo + paras)


def estilo_grafico(ch, size=20):
    ch.has_title = False
    ch.font.size = Pt(size); ch.font.name = BODY; ch.font.color.rgb = rgb(INK)


# ----------------------------------------------------------------------------- encabezado
rect(0, 0, 120, 15.2, DARK, name="encabezado")
text(2.5, 1.4, 98, 8.6, [
    {"runs": [R("¿Ahorra inventario o protege la disponibilidad?", font=HEAD, size=86, bold=True, color=WHITE)], "after": 6},
    {"runs": [R("Punto de reorden dinámico basado en la predicción del tiempo de entrega (Olist, Brasil 2016–2018)",
                font=HEAD, size=44, color="CADCFC")], "after": 0}])
text(2.5, 11.2, 98, 3.2, [
    {"runs": [R("Juan Alfredo Catu Mux · Mario Roberto Ochoa · Marco Antonio García", size=30, bold=True, color=WHITE)], "after": 2},
    {"runs": [R("Investigación en Data Science · 8vo. trimestre · Business Intelligence · noviembre de 2026", size=26, color="CADCFC")], "after": 0}])
# sello del resultado
sello = rect(98.5, 2.6, 19, 10.0, "F4F7FB", MSO_SHAPE.ROUNDED_RECTANGLE, name="sello")
text(99.3, 3.1, 17.4, 9.2, [
    {"runs": [R("RESULTADO DE LA H1", size=22, bold=True, color=MUTED)], "align": PP_ALIGN.CENTER, "after": 2},
    {"runs": [R("No se confirma", font=HEAD, size=46, bold=True, color=ORANGE)], "align": PP_ALIGN.CENTER, "after": 4},
    {"runs": [R("la dinámica necesita ", size=24, color=INK), R("+7.8 %", size=24, bold=True, color=INK),
              R(" de inventario para 95 % de servicio", size=24, color=INK)], "align": PP_ALIGN.CENTER, "after": 0}],
     anchor=MSO_ANCHOR.MIDDLE)

# ----------------------------------------------------------------------------- columnas
M, G, TOP = 2.5, 1.6, 17.0
W = (120 - 2 * M - 3 * G) / 4
X = [M + i * (W + G) for i in range(4)]
Y0 = TOP + 3.6

# ---- 1. Planteamiento
x = X[0]
encabezado_col(x, TOP, W, 1, "Planteamiento")
tarjeta(x, Y0, W, 11.0, "Tema", [[
    R("Las ventas en línea dependen de tener stock cuando el cliente compra. El "), R("punto de reorden (ROP)", bold=True),
    R(" clásico usa un tiempo de entrega histórico fijo; uno "), R("dinámico", bold=True),
    R(" lo predice con Machine Learning pedido a pedido. Se estudia si esa predicción mejora la gestión del inventario.")]])
y = Y0 + 11.0 + 1.0
tarjeta(x, y, W, 9.6, "Pregunta de investigación", [[
    R("¿Un ROP dinámico, calculado con la predicción del tiempo de entrega y su variabilidad, gestiona el inventario mejor que el ROP clásico?",
      italic=True, size=29, color=DARK)]], fill=TINT_B)
y += 9.6 + 1.0
tarjeta(x, y, W, 21.6, "Hipótesis (preregistrada)", [
    [R("H1: ", bold=True, color=BLUE), R("para lograr 95 % de servicio por ciclo, el ROP dinámico necesita ")
     , R("menos inventario promedio", bold=True), R(" que el clásico.")],
    [R("H0: ", bold=True, color=MUTED), R("necesita igual o más inventario.")],
    {"runs": [R("Métrica: ", bold=True), R("Reducción95 = (Inv95 clásica − Inv95 dinámica) / Inv95 clásica, por categoría y bloque. Prueba unilateral con modelo mixto, α = 0.05.")], "after": 10},
    {"runs": [R("Registrada en git antes de evaluar: fechas, unidades, métrica, prueba y α = 0.05 quedaron fijas.",
                size=23, italic=True, color=MUTED)], "after": 0}])
y += 21.6 + 1.0
tarjeta(x, y, W, 85.5 - y, "Datos", [
    {"runs": [R("Olist Brazilian E-Commerce Public Dataset (9 tablas).")], "after": 8},
    {"runs": [R("96,470", font=HEAD, size=40, bold=True, color=BLUE), R("  pedidos entregados (sep-2016 a ago-2018)")], "after": 2},
    {"runs": [R("17", font=HEAD, size=40, bold=True, color=BLUE), R("  categorías con demanda regular, elegidas solo con datos de 2017")], "after": 2},
    {"runs": [R("45", font=HEAD, size=40, bold=True, color=BLUE), R("  variables sin fuga de información, disponibles al momento de la compra")], "after": 0}])

# ---- 2. ¿Cómo se respondió?
x = X[1]
encabezado_col(x, TOP, W, 2, "¿Cómo se respondió?")
pasos = [("Validación cruzada temporal en 3 niveles",
          "Modelos: jun–nov 2017 · variante del ROP: ago–nov 2017 · evaluación única: 4 bloques de 2018. Siempre se entrena con lo entregado antes de cada periodo."),
         ("11 familias de modelos del tiempo de entrega",
          "Lineal, árboles, boosting, supervivencia, distribucionales y redes neuronales; 437 configuraciones con Optuna."),
         ("Simulación Monte Carlo de inventario",
          "Revisión diaria (s, Q), ventas perdidas, Q = 14 días, 9 valores de z, 1,000 réplicas con números aleatorios comunes."),
         ("Métrica y prueba",
          "Inventario necesario para 95 % de servicio (Inv95); reducción de la dinámica frente a la clásica; modelo lineal mixto con efecto aleatorio de categoría.")]
y = Y0
h_paso = 6.6
for i, (t, d) in enumerate(pasos, 1):
    c = rect(x, y + 0.2, 1.9, 1.9, BLUE, MSO_SHAPE.OVAL, name=f"paso_{i}")
    tf = c.text_frame; tf.margin_left = tf.margin_right = 0; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = str(i)
    r.font.size = Pt(28); r.font.bold = True; r.font.color.rgb = rgb(WHITE); r.font.name = HEAD
    text(x + 2.6, y, W - 2.6, h_paso, [
        {"runs": [R(t, size=29, bold=True, color=DARK)], "after": 4},
        {"runs": [R(d, size=25)], "after": 0}])
    y += h_paso + 0.4
# fórmula
y += 0.2
tarjeta(x, y, W, 6.4, None, [
    {"runs": [R("ROP", bold=True, size=27, color=DARK), R(" = d̂·L + z·√(L·σd² + d̂²·σL²)", size=27, color=DARK)], "after": 6},
    {"runs": [R("Clásica: L y σL históricos de la categoría. Dinámica: L y σL predichos por el modelo para los pedidos del día.", size=23, color=MUTED)], "after": 0}],
    name="formula")
y += 6.4 + 1.0
# gráfico pinball
text(x, y, W, 2.6, [[R("Error de predicción en 2017 (pérdida pinball, días)", size=27, bold=True, color=DARK)]])
fam = [("XGBoost AFT (supervivencia)", 1.438), ("Regla: plazo prometido × razón", 1.543), ("Random Forest cuantílico", 1.544),
       ("LightGBM", 1.561), ("Random Forest", 1.563), ("CatBoost", 1.670), ("Red neuronal (distribución)", 1.684),
       ("NGBoost", 1.814), ("Red neuronal (punto)", 1.844), ("Lineal (Ridge)", 1.849), ("XGBoost", 1.955)]
cd = CategoryChartData(); cd.categories = [f for f, _ in fam][::-1]; cd.add_series("pinball", [v for _, v in fam][::-1])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Cm(x), Cm(y + 2.6), Cm(W), Cm(85.5 - y - 4.6), cd)
gf.name = "grafico_modelos"
ch = gf.chart; estilo_grafico(ch, 19); ch.has_legend = False
pl = ch.plots[0]; pl.gap_width = 45; pl.has_data_labels = True
pl.data_labels.number_format = "0.000"; pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END; pl.data_labels.font.size = Pt(18)
ser = pl.series[0]; ser.format.fill.solid(); ser.format.fill.fore_color.rgb = rgb("B8C2CE")
n = len(fam)
for i, (f_, _) in enumerate(fam[::-1]):
    if f_.startswith("XGBoost AFT"):
        pt = ser.points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = rgb(BLUE)
    if f_.startswith("Regla"):
        pt = ser.points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = rgb("5B6470")
va = ch.value_axis; va.minimum_scale = 1.0; va.maximum_scale = 2.2; va.has_major_gridlines = False; va.visible = False
ca = ch.category_axis; ca.tick_labels.font.size = Pt(18); ca.format.line.color.rgb = rgb(GRID)
text(x, 85.5 - 2.0, W, 2.0, [[R("XGBoost AFT es el único modelo que supera a la regla simple (−6.8 %). Se usó como política dinámica.", size=21, italic=True, color=MUTED)]])

# ---- 3. Resultados de la H1
x = X[2]
encabezado_col(x, TOP, W, 3, "Resultado de la hipótesis")
rect(x, Y0, W, 15.6, TINT_O, MSO_SHAPE.ROUNDED_RECTANGLE, name="veredicto")
text(x + 1.0, Y0 + 0.7, W - 2.0, 3.0, [[R("Evaluación única en 2018 (4 bloques · 17 categorías)", size=26, bold=True, color=DARK)]])
text(x + 1.0, Y0 + 3.4, 11.5, 7.0, [{"runs": [R("+7.8 %", font=HEAD, size=88, bold=True, color=ORANGE)], "after": 0}], anchor=MSO_ANCHOR.MIDDLE)
text(x + 12.8, Y0 + 3.6, W - 13.8, 7.0, [[R("más inventario necesita la dinámica para lograr 95 % de servicio", size=27, bold=True, color=INK)]],
     anchor=MSO_ANCHOR.MIDDLE)
text(x + 1.0, Y0 + 10.6, W - 2.0, 4.8, [
    {"runs": [R("Modelo mixto: IC 95 % de −12.4 % a −3.2 % de reducción · p unilateral = 0.9996 · a favor de la dinámica en 3 de 17 categorías.", size=24)], "after": 4},
    {"runs": [R("Decisión: no se rechaza H0.", size=26, bold=True, color=ORANGE)], "after": 0}])
y = Y0 + 15.6 + 1.0
# curvas servicio–inventario
text(x, y, W, 2.6, [[R("Las dos políticas recorren la misma curva servicio–inventario", size=27, bold=True, color=DARK)]])
xy = XyChartData()
cls = [(9.718, .528), (13.068, .655), (16.698, .787), (18.929, .831), (22.183, .880), (25.286, .914), (27.362, .932), (29.412, .948), (32.994, .964)]
dyn = [(10.186, .541), (14.187, .707), (18.505, .816), (21.129, .866), (24.454, .918), (28.407, .948), (30.899, .965), (33.034, .970), (37.175, .981)]
for nombre, pts in [("Clásica", cls), ("Dinámica (XGBoost AFT)", dyn), ("Objetivo 95 %", [(5, .95), (40, .95)])]:
    se = xy.add_series(nombre)
    for a, b in pts:
        se.add_data_point(a, 100 * b)
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Cm(x), Cm(y + 2.6), Cm(W), Cm(20.5), xy)
gf.name = "grafico_curvas"
ch = gf.chart; estilo_grafico(ch, 19)
ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(19)
for se, col, w_, dash in zip(ch.plots[0].series, ["1F2933", BLUE, ORANGE], [3.5, 4.5, 2.0], [False, False, True]):
    se.format.line.color.rgb = rgb(col); se.format.line.width = Pt(w_); se.smooth = False
    if dash:
        from pptx.enum.dml import MSO_LINE_DASH_STYLE
        se.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH; se.marker.style = XL_MARKER_STYLE.NONE
    else:
        se.marker.style = XL_MARKER_STYLE.CIRCLE; se.marker.size = 9
        se.marker.format.fill.solid(); se.marker.format.fill.fore_color.rgb = rgb(col); se.marker.format.line.color.rgb = rgb(col)
va = ch.value_axis; va.minimum_scale = 50; va.maximum_scale = 100; va.major_unit = 10
va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = rgb(GRID); va.tick_labels.font.size = Pt(18)
va.has_title = True; va.axis_title.text_frame.text = "servicio por ciclo (%)"
va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(19); va.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
ca = ch.category_axis; ca.minimum_scale = 5; ca.maximum_scale = 40; ca.major_unit = 5; ca.has_major_gridlines = False
ca.tick_labels.font.size = Pt(18); ca.has_title = True; ca.axis_title.text_frame.text = "inventario promedio (días de cobertura)"
ca.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(19); ca.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
y += 2.6 + 20.5 + 0.4
text(x, y, W, 3.2, [[R("Cada punto es un valor de z (promedio de 17 categorías y 4 bloques). Con el mismo z, la dinámica queda más arriba y más a la derecha: más servicio con más inventario.", size=21, italic=True, color=MUTED)]])
y += 3.2 + 1.0
# barras de robustez
text(x, y, W, 2.6, [[R("Reducción de inventario para 95 % (%): negativa en todos los análisis", size=27, bold=True, color=DARK)]])
rob = [("Global (modelo mixto)", -7.8), ("Bloque 1 (ene–feb)", -5.2), ("Bloque 2 (mar–abr)", -9.2), ("Bloque 3 (abr–jun)", -6.7),
       ("Bloque 4 (jun–ago)", -8.9), ("Q = 7 días", -2.8), ("Categoría × región", -6.7)]
cd = CategoryChartData(); cd.categories = [a for a, _ in rob][::-1]; cd.add_series("reducción", [b for _, b in rob][::-1])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Cm(x), Cm(y + 2.6), Cm(W), Cm(85.5 - y - 2.6), cd)
gf.name = "grafico_robustez"
ch = gf.chart; estilo_grafico(ch, 19); ch.has_legend = False
pl = ch.plots[0]; pl.gap_width = 45; pl.has_data_labels = True
pl.data_labels.number_format = '+0.0" %";−0.0" %"'; pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END; pl.data_labels.font.size = Pt(18)
ser = pl.series[0]; ser.invert_if_negative = False; ser.format.fill.solid(); ser.format.fill.fore_color.rgb = rgb("F0A584")
ser.points[len(rob) - 1].format.fill.solid(); ser.points[len(rob) - 1].format.fill.fore_color.rgb = rgb(ORANGE)
va = ch.value_axis; va.minimum_scale = -12; va.maximum_scale = 0; va.visible = False; va.has_major_gridlines = False
ca = ch.category_axis; ca.tick_labels.font.size = Pt(18); ca.format.line.color.rgb = rgb(GRID)
from pptx.enum.chart import XL_TICK_LABEL_POSITION
ca.tick_label_position = XL_TICK_LABEL_POSITION.HIGH

# ---- 4. Hallazgo y conclusiones
x = X[3]
encabezado_col(x, TOP, W, 4, "Hallazgo y conclusiones")
rect(x, Y0, W, 27.0, TINT_B, MSO_SHAPE.ROUNDED_RECTANGLE, name="hallazgo")
text(x + 1.0, Y0 + 0.7, W - 2.0, 4.2, [
    {"runs": [R("Hallazgo exploratorio: protege mejor la disponibilidad", font=HEAD, size=33, bold=True, color=DARK)], "after": 2},
    {"runs": [R("No preregistrado; mismo z = 1.65 en ambas políticas", size=22, italic=True, color=MUTED)], "after": 0}])
stats = [("−41 %", "ventas perdidas", "16 de 17 categorías"), ("17/17", "categorías con menos días de quiebre", "p < 0.0001"),
         ("+12 %", "inventario (el costo de proteger más)", "24.5 vs 22.2 días")]
cw = (W - 2.0 - 1.0) / 3
for i, (big, lab, sub) in enumerate(stats):
    xx = x + 1.0 + i * (cw + 0.5)
    text(xx, Y0 + 5.6, cw, 4.0, [{"runs": [R(big, font=HEAD, size=58, bold=True, color=BLUE if i < 2 else ORANGE)], "align": PP_ALIGN.CENTER, "after": 0}],
         anchor=MSO_ANCHOR.MIDDLE)
    text(xx, Y0 + 9.8, cw, 4.6, [{"runs": [R(lab, size=22, bold=True)], "align": PP_ALIGN.CENTER, "after": 2},
                                 {"runs": [R(sub, size=20, color=MUTED)], "align": PP_ALIGN.CENTER, "after": 0}])
# costo vs b
text(x + 1.0, Y0 + 14.8, W - 2.0, 2.4, [[R("Ahorro de costo total según el costo de la venta perdida", size=25, bold=True, color=DARK)]])
cd = CategoryChartData(); cd.categories = ["10 %", "25 %", "50 %", "100 %"]; cd.add_series("ahorro", [-4.2, 4.7, 13.8, 23.1])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Cm(x + 0.6), Cm(Y0 + 17.0), Cm(W - 1.2), Cm(9.6), cd)
gf.name = "grafico_costos"
ch = gf.chart; estilo_grafico(ch, 19); ch.has_legend = False
pl = ch.plots[0]; pl.gap_width = 60; pl.has_data_labels = True
pl.data_labels.number_format = '+0.0" %";−0.0" %"'; pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END; pl.data_labels.font.size = Pt(19); pl.data_labels.font.bold = True
ser = pl.series[0]; ser.invert_if_negative = False
for i, v in enumerate([-4.2, 4.7, 13.8, 23.1]):
    pt = ser.points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = rgb(BLUE if v > 0 else "9AA5B1")
va = ch.value_axis; va.minimum_scale = -8; va.maximum_scale = 28; va.visible = False; va.has_major_gridlines = False
ca = ch.category_axis; ca.tick_labels.font.size = Pt(19); ca.format.line.color.rgb = rgb(GRID)
ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
ca.has_title = True; ca.axis_title.text_frame.text = "costo de una venta perdida (% del precio) · z = 1.65"
ca.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(18); ca.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False

y = Y0 + 27.0 + 1.0
tarjeta(x, y, W, 11.4, "Respuesta a la pregunta", [[
    R("No en el sentido planteado: el ROP dinámico "), R("no ahorra inventario", bold=True),
    R(" para lograr 95 % de servicio. Sí "), R("protege mejor la disponibilidad", bold=True),
    R(" con el mismo z y se adapta cuando el tiempo de entrega se alarga: +14 puntos de servicio en ene–feb 2018.")]], fill=TINT)
y += 11.4 + 1.0
tarjeta(x, y, W, 85.5 - y, "Conclusiones", [
    {"runs": [R("Predecir mejor el tiempo de entrega (−6.8 % de error) no mueve la curva servicio–inventario; solo cambia dónde se ubica la política.")], "bullet": True, "after": 8},
    {"runs": [R("Conviene elegir la dinámica cuando la venta perdida es cara (≥ 50 % del precio): ahorra 14–23 % del costo total. Si es barata, conviene la clásica.")], "bullet": True, "after": 8},
    {"runs": [R("La ventaja en disponibilidad es exploratoria: hay que confirmarla con datos nuevos y una hipótesis registrada de antemano.")], "bullet": True, "after": 8},
    {"runs": [R("Limitación: el tiempo de entrega al cliente se usa como aproximación del de reabastecimiento; los costos son supuestos.", size=22, italic=True, color=MUTED)], "after": 0}],
    fill=TINT)

from pptx.oxml.ns import qn
from lxml import etree
for shp in s.shapes:
    if shp.has_chart:
        for dpt in shp.chart._chartSpace.iter(qn("c:dPt")):
            if dpt.find(qn("c:invertIfNegative")) is None:
                e = etree.Element(qn("c:invertIfNegative")); e.set("val", "0")
                dpt.find(qn("c:idx")).addnext(e)
prs.save(OUT)
print("ok", OUT)
