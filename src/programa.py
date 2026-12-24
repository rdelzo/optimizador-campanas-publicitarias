# -*- coding: utf-8 -*-
"""Dulceverso | Procesamiento integrado de campañas + comerciales + K-means.

Ejecución local:
 python dulceverso_programa.py --publicidad Dulceverso_Campanas_Publicitarias_2025.xlsx \
   --comercial Dulceverso_Entradas_Modelo_2025.xlsx --salida resultados_dulceverso

Colab: utilizar Dulceverso_Programa_Colab.ipynb; solicita los dos Excel.

El entrenamiento K-means y el cálculo del IDC reproducen el código anterior.
Las características creativas se incorporan como atributos de planificación;
no se infiere causalidad ni atribución a publicaciones individuales.
"""
import argparse
import json
import shutil
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

try:
    from mlxtend.preprocessing import TransactionEncoder
    from mlxtend.frequent_patterns import fpgrowth, association_rules
    TIENE_MLXTEND = True
except ImportError:
    TIENE_MLXTEND = False
    warnings.warn('mlxtend no está instalado; FP-Growth se omitirá. Instala: pip install mlxtend==0.23.4')

SEMILLA = 20251112
INICIO = pd.Timestamp('2025-01-01')
CORTE_HISTORICO = pd.Timestamp('2025-07-01')
FIN_EXCLUSIVO = pd.Timestamp('2026-01-01')
MIN_EXPUESTOS = 20
MIN_COMPRADORES = 3
MIN_EXPUESTOS_SECUNDARIA = 10
MIN_COMPRADORES_SECUNDARIA = 1
SOPORTE_MINIMO = 0.03
CONFIANZA_MINIMA = 0.15
LIFT_MINIMO = 1.05

HOJAS_PUBLICIDAD = {
    'campanas': '01_Campanas',
    'publicaciones': '02_Publicaciones',
    'ideas': '03_Ideas_Propuestas',
}
HOJAS_COMERCIAL = {
    'clientes': '01_Clientes',
    'respuestas': '04_Respuesta_Campana',
    'pedidos': '05_Pedidos',
    'detalle': '06_Detalle_Pedido',
    'inversion': '07_Inversion',
}
REQUERIDAS = {
 'campanas': ['ID_CAMPANA','NOMBRE_CAMPANA','OBJETIVO_INMEDIATO','FECHA_INICIO','FECHA_FIN','PRODUCTO_CATEGORIA','TIPO_INCENTIVO','CANAL_PRINCIPAL'],
 'publicaciones': ['ID_PUBLICACION','ID_CAMPANA','FECHA_PUBLICACION','CANAL','FORMATO','TIPO_CONTENIDO','ALCANCE_TOTAL','IMPRESIONES_TOTAL','ME_GUSTA','COMENTARIOS','COMPARTIDOS','GUARDADOS','CLICS_ENLACE','RESPUESTAS_MENSAJES'],
 'ideas': ['ID_CAMPANA','CONCEPTO_CREATIVO_PROPUESTO','MENSAJE_PROPUESTO','FORMATO_RECOMENDADO','ESTADO_INFORMACION'],
 'clientes': ['ID_CLIENTE','FECHA_ALTA'],
 'respuestas': ['ID_RESPUESTA','ID_CLIENTE','ID_CAMPANA','FECHA_PRIMER_CONTACTO','EXPUESTO_IDENTIFICABLE','INTERACTUO','CONSULTO','COMPRO','ID_PEDIDO','TIPO_ATRIBUCION'],
 'pedidos': ['ID_PEDIDO','ID_CLIENTE','ID_CAMPANA_ATRIBUIDA','FECHA_PEDIDO','ESTADO_PEDIDO','MONTO_BRUTO','DESCUENTO','MONTO_NETO','TIPO_ATRIBUCION'],
 'detalle': ['ID_DETALLE','ID_PEDIDO','CANTIDAD','PRECIO_UNITARIO','SUBTOTAL'],
 'inversion': ['ID_GASTO','ID_CAMPANA','FECHA_GASTO','TIPO_GASTO','MONTO_GASTO'],
}

def leer_archivo(ruta, nombres, etiqueta):
    ruta = Path(ruta)
    if not ruta.is_file():
        raise FileNotFoundError(f'No se encontró el archivo {etiqueta}: {ruta}')
    archivo = pd.ExcelFile(ruta)
    faltan = sorted(set(nombres.values()) - set(archivo.sheet_names))
    if faltan:
        raise ValueError(f'{etiqueta}: faltan hojas {faltan}; disponibles: {archivo.sheet_names}')
    datos_leidos = {}
    for alias, hoja in nombres.items():
        tabla = pd.read_excel(archivo, sheet_name=hoja)
        tabla.columns = tabla.columns.astype(str).str.strip()
        faltan_columnas = sorted(set(REQUERIDAS[alias]) - set(tabla.columns))
        if faltan_columnas:
            raise ValueError(f'{etiqueta}, hoja {hoja}: faltan columnas {faltan_columnas}')
        datos_leidos[alias] = tabla
    return datos_leidos

def ejecutar(archivo_publicidad, archivo_comercial, carpeta_salida):
    global CARPETA, clientes, campanas, publicaciones, respuestas, pedidos, detalle, inversion, ideas, datos
    CARPETA = Path(carpeta_salida)
    CARPETA.mkdir(parents=True, exist_ok=True)
    a = leer_archivo(archivo_publicidad, HOJAS_PUBLICIDAD, 'Base publicitaria')
    b = leer_archivo(archivo_comercial, HOJAS_COMERCIAL, 'Base comercial')
    # Se mantienen las siete entidades originales, con su tabla fuente explícita.
    clientes, campanas = b['clientes'], a['campanas']
    publicaciones, respuestas = a['publicaciones'], b['respuestas']
    pedidos, detalle, inversion, ideas = b['pedidos'], b['detalle'], b['inversion'], a['ideas']
    datos = {
        '01_Clientes': clientes, '02_Campanas': campanas,
        '03_Publicaciones': publicaciones, '04_Respuesta_Campana': respuestas,
        '05_Pedidos': pedidos, '06_Detalle_Pedido': detalle,
        '07_Inversion': inversion,
    }
    print('Datos de entrada cargados:')
    for nombre, tabla in datos.items():
        print(f'  {nombre}: {len(tabla):,} filas')
    HOJAS = list(datos.keys())
    for nombre, tabla in datos.items():
        tabla.columns = tabla.columns.str.strip()
        for columna in tabla.select_dtypes(include="object").columns:
            tabla[columna] = tabla[columna].map(
                lambda valor: valor.strip() if isinstance(valor, str) else valor
            )
        tabla.replace({"": np.nan, "-": np.nan}, inplace=True)

    clientes = datos["01_Clientes"]
    campanas = datos["02_Campanas"]
    publicaciones = datos["03_Publicaciones"]
    respuestas = datos["04_Respuesta_Campana"]
    pedidos = datos["05_Pedidos"]
    detalle = datos["06_Detalle_Pedido"]
    inversion = datos["07_Inversion"]

    for tabla in datos.values():
        for columna in tabla.columns:
            if columna.startswith("FECHA"):
                original = tabla[columna].notna()
                tabla[columna] = pd.to_datetime(
                    tabla[columna], errors="coerce"
                )
                if (original & tabla[columna].isna()).any():
                    raise ValueError(f"Fecha inválida en {columna}")

    def exigir(condicion, mensaje):
        if not bool(condicion):
            raise ValueError(mensaje)

    def validar_clave(tabla, columna):
        exigir(tabla[columna].notna().all(), f"Clave vacía: {columna}")
        exigir(tabla[columna].is_unique, f"Clave duplicada: {columna}")

    def validar_relacion(tabla, columna, universo, permite_vacios=False):
        valores = tabla[columna]
        if not permite_vacios:
            exigir(valores.notna().all(), f"Faltan valores: {columna}")
        faltantes = set(valores.dropna()) - set(universo)
        exigir(not faltantes, f"Referencias inexistentes en {columna}: {faltantes}")

    for tabla, clave in [
        (clientes, "ID_CLIENTE"),
        (campanas, "ID_CAMPANA"),
        (publicaciones, "ID_PUBLICACION"),
        (respuestas, "ID_RESPUESTA"),
        (pedidos, "ID_PEDIDO"),
        (detalle, "ID_DETALLE"),
        (inversion, "ID_GASTO"),
    ]:
        validar_clave(tabla, clave)

    validar_relacion(pedidos, "ID_CLIENTE", clientes.ID_CLIENTE)
    validar_relacion(respuestas, "ID_CLIENTE", clientes.ID_CLIENTE)
    validar_relacion(respuestas, "ID_CAMPANA", campanas.ID_CAMPANA)
    validar_relacion(detalle, "ID_PEDIDO", pedidos.ID_PEDIDO)
    validar_relacion(inversion, "ID_CAMPANA", campanas.ID_CAMPANA)
    validar_relacion(
        publicaciones, "ID_CAMPANA", campanas.ID_CAMPANA, True
    )
    validar_relacion(
        pedidos, "ID_CAMPANA_ATRIBUIDA", campanas.ID_CAMPANA, True
    )

    exigir(
        not respuestas.duplicated(["ID_CLIENTE", "ID_CAMPANA"]).any(),
        "Hay más de una respuesta por cliente–campaña."
    )

    for columna in ["MONTO_BRUTO", "DESCUENTO", "MONTO_NETO"]:
        pedidos[columna] = pd.to_numeric(pedidos[columna], errors="raise")

    for columna in ["CANTIDAD", "PRECIO_UNITARIO", "SUBTOTAL"]:
        detalle[columna] = pd.to_numeric(detalle[columna], errors="raise")

    inversion["MONTO_GASTO"] = pd.to_numeric(
        inversion["MONTO_GASTO"], errors="raise"
    )

    exigir((pedidos.MONTO_NETO >= 0).all(), "Hay importes negativos.")
    exigir((detalle.CANTIDAD > 0).all(), "Hay cantidades no positivas.")
    exigir(
        np.allclose(
            pedidos.MONTO_NETO,
            pedidos.MONTO_BRUTO - pedidos.DESCUENTO,
        ),
        "Monto neto inconsistente."
    )
    exigir(
        np.allclose(
            detalle.SUBTOTAL,
            detalle.CANTIDAD * detalle.PRECIO_UNITARIO,
        ),
        "Subtotales inconsistentes."
    )

    control_detalle = detalle.groupby("ID_PEDIDO").SUBTOTAL.sum()
    control_pedidos = pedidos.set_index("ID_PEDIDO").MONTO_BRUTO
    exigir(
        np.allclose(
            control_pedidos,
            control_detalle.reindex(control_pedidos.index),
        ),
        "Los detalles no coinciden con el monto bruto del pedido."
    )

    for tabla, columna in [
        (pedidos, "FECHA_PEDIDO"),
        (publicaciones, "FECHA_PUBLICACION"),
        (respuestas, "FECHA_PRIMER_CONTACTO"),
        (inversion, "FECHA_GASTO"),
    ]:
        exigir(
            tabla[columna].ge(INICIO).all()
            and tabla[columna].lt(FIN_EXCLUSIVO).all(),
            f"Hay fechas fuera del periodo en {columna}."
        )

    exigir(
        campanas.FECHA_FIN.ge(campanas.FECHA_INICIO).all(),
        "Hay campañas con cierre anterior al inicio."
    )

    control_fechas = pedidos.merge(
        clientes[["ID_CLIENTE", "FECHA_ALTA"]],
        on="ID_CLIENTE",
        validate="many_to_one",
    )
    exigir(
        control_fechas.FECHA_PEDIDO.ge(control_fechas.FECHA_ALTA).all(),
        "Hay compras anteriores al alta del cliente."
    )

    atribuidos = pedidos.dropna(subset=["ID_CAMPANA_ATRIBUIDA"]).merge(
        campanas[["ID_CAMPANA", "FECHA_INICIO", "FECHA_FIN"]],
        left_on="ID_CAMPANA_ATRIBUIDA",
        right_on="ID_CAMPANA",
        validate="many_to_one",
    )
    exigir(
        (
            atribuidos.FECHA_PEDIDO.ge(atribuidos.FECHA_INICIO)
            & atribuidos.FECHA_PEDIDO.le(atribuidos.FECHA_FIN)
        ).all(),
        "Hay pedidos fuera del periodo de su campaña."
    )

    for columna in ["EXPUESTO_IDENTIFICABLE", "INTERACTUO", "CONSULTO", "COMPRO"]:
        normalizados = (
            respuestas[columna].astype(str)
            .str.strip().str.lower().replace({"sí": "si"})
        )
        exigir(
            normalizados.isin(["si", "no"]).all(),
            f"Valores no reconocidos en {columna}."
        )
        respuestas[columna] = normalizados.eq("si")

    compras_respuesta = respuestas.loc[respuestas.COMPRO].merge(
        pedidos[
            ["ID_PEDIDO", "ID_CLIENTE", "ID_CAMPANA_ATRIBUIDA"]
        ],
        on="ID_PEDIDO",
        how="left",
        suffixes=("", "_PEDIDO"),
        validate="many_to_one",
    )

    exigir(
        compras_respuesta.ID_CLIENTE_PEDIDO.notna().all(),
        "Una respuesta con compra no tiene pedido válido."
    )
    exigir(
        (
            compras_respuesta.ID_CLIENTE
            == compras_respuesta.ID_CLIENTE_PEDIDO
        ).all(),
        "Cliente de respuesta y pedido no coinciden."
    )
    exigir(
        (
            compras_respuesta.ID_CAMPANA
            == compras_respuesta.ID_CAMPANA_ATRIBUIDA
        ).all(),
        "Campaña de respuesta y pedido no coinciden."
    )

    exigir(
        respuestas.loc[respuestas.COMPRO, "ID_PEDIDO"].is_unique,
        "Un pedido está asociado a varias respuestas."
    )

    VALIDOS = ["Entregado", "Confirmado"]
    pedidos_validos = pedidos[
        pedidos.ESTADO_PEDIDO.isin(VALIDOS)
    ].copy()

    resumen_entrada = pd.DataFrame({
        "HOJA": HOJAS,
        "REGISTROS": [len(datos[n]) for n in HOJAS],
    })


    # Una idea por campaña: se usa como propuesta creativa, no como historial comprobado.
    exigir(ideas['ID_CAMPANA'].notna().all(), 'Hay ideas sin ID_CAMPANA')
    exigir(ideas['ID_CAMPANA'].is_unique, 'Las ideas tienen ID_CAMPANA duplicado')
    validar_relacion(ideas,'ID_CAMPANA',campanas.ID_CAMPANA)
    # No se permite crear una unión multiplicativa entre ideas y campañas.
    if 'ESTADO_INFORMACION' in ideas:
        print('Ideas publicitarias cargadas como propuestas; no se atribuirán resultados históricos a su creatividad.')

    VARIABLES_RFM = [
        "RECENCIA_DIAS",
        "FRECUENCIA_PEDIDOS",
        "VALOR_MONETARIO",
    ]

    def calcular_rfm(corte):
        """
        Utiliza exclusivamente compras anteriores al corte.
        Los clientes sin compras previas no reciben valores RFM artificiales.
        """
        historial = pedidos_validos[
            pedidos_validos.FECHA_PEDIDO.lt(corte)
        ]

        rfm = historial.groupby("ID_CLIENTE").agg(
            ULTIMA_COMPRA=("FECHA_PEDIDO", "max"),
            FRECUENCIA_PEDIDOS=("ID_PEDIDO", "nunique"),
            VALOR_MONETARIO=("MONTO_NETO", "sum"),
            TICKET_PROMEDIO=("MONTO_NETO", "mean"),
        ).reset_index()

        rfm["RECENCIA_DIAS"] = (
            corte.normalize() - rfm.ULTIMA_COMPRA.dt.normalize()
        ).dt.days

        rfm["FECHA_CORTE_EXCLUSIVA"] = corte
        return rfm

    def transformar_rfm(rfm):
        # Reduce asimetría sin introducir categorías predeterminadas.
        return np.log1p(rfm[VARIABLES_RFM].astype(float))

    def entrenar_segmentador(rfm, nombre):
        exigir(len(rfm) >= 12, f"Historial insuficiente para {nombre}.")

        X = transformar_rfm(rfm)
        scaler = StandardScaler()
        Z = scaler.fit_transform(X)

        distintos = len(np.unique(Z, axis=0))
        max_k = min(8, len(rfm) - 1, distintos - 1)
        exigir(max_k >= 2, "No existe variabilidad suficiente para K-means.")

        minimo_grupo = max(5, int(np.ceil(len(rfm) * 0.03)))
        evaluaciones = []
        candidatos = {}

        for k in range(2, max_k + 1):
            modelo = KMeans(
                n_clusters=k,
                n_init=30,
                random_state=SEMILLA,
            )
            etiquetas = modelo.fit_predict(Z)
            tamanos = pd.Series(etiquetas).value_counts()

            if len(tamanos) != k:
                continue

            fila = {
                "K": k,
                "INERCIA": modelo.inertia_,
                "SILUETA": silhouette_score(Z, etiquetas),
                "DAVIES_BOULDIN": davies_bouldin_score(Z, etiquetas),
                "CALINSKI_HARABASZ": calinski_harabasz_score(Z, etiquetas),
                "MIN_CLIENTES_GRUPO": tamanos.min(),
                "ELEGIBLE": tamanos.min() >= minimo_grupo,
            }
            evaluaciones.append(fila)
            candidatos[k] = modelo

        evaluacion = pd.DataFrame(evaluaciones)
        elegibles = evaluacion[evaluacion.ELEGIBLE]

        exigir(
            not elegibles.empty,
            "Ningún K cumple el tamaño mínimo. Revisa datos y umbral."
        )

        mejor = elegibles.sort_values(
            ["SILUETA", "K"], ascending=[False, True]
        ).iloc[0]
        k_elegido = int(mejor.K)
        modelo = candidatos[k_elegido]

        # Estabilidad: comparación de particiones, no exactitud predictiva.
        estabilidad = []
        for semilla in range(10):
            otro = KMeans(
                n_clusters=k_elegido,
                n_init=20,
                random_state=semilla,
            ).fit_predict(Z)

            estabilidad.append({
                "SEMILLA": semilla,
                "ARI_FRENTE_MODELO": adjusted_rand_score(
                    modelo.labels_, otro
                ),
            })

        resultado = rfm.copy()
        resultado["CLUSTER"] = modelo.labels_

        # Nombres neutros: no imponer "frecuente" o "en riesgo".
        resultado["SEGMENTO"] = resultado.CLUSTER.map(
            lambda c: f"S{int(c) + 1}"
        )

        perfil = resultado.groupby("SEGMENTO").agg(
            CLIENTES=("ID_CLIENTE", "nunique"),
            RECENCIA_MEDIANA=("RECENCIA_DIAS", "median"),
            FRECUENCIA_MEDIANA=("FRECUENCIA_PEDIDOS", "median"),
            GASTO_MEDIANO=("VALOR_MONETARIO", "median"),
            INGRESOS=("VALOR_MONETARIO", "sum"),
        ).reset_index()

        perfil["PARTICIPACION_CLIENTES"] = perfil.CLIENTES / len(resultado)

        # Guardar scaler y algoritmo; log1p se aplica antes de predict.
        pipeline = Pipeline([
            ("escalador", scaler),
            ("kmeans", modelo),
        ])

        joblib.dump({
            "pipeline": pipeline,
            "transformacion_previa": "numpy.log1p",
            "variables": VARIABLES_RFM,
            "fecha_corte_exclusiva": str(rfm.FECHA_CORTE_EXCLUSIVA.iloc[0]),
            "k": k_elegido,
        }, CARPETA / f"modelo_{nombre}.joblib")

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(evaluacion.K, evaluacion.INERCIA, marker="o")
        axes[0].set(title="Método del codo", xlabel="K", ylabel="Inercia")

        axes[1].plot(evaluacion.K, evaluacion.SILUETA, marker="o")
        axes[1].axvline(k_elegido, color="red", linestyle="--")
        axes[1].set(title="Coeficiente de silueta", xlabel="K", ylabel="Silueta")

        fig.suptitle(nombre)
        fig.tight_layout()
        fig.savefig(CARPETA / f"evaluacion_{nombre}.png", dpi=180)
        plt.close(fig)

        print(
            f"{nombre}: K={k_elegido}, "
            f"silueta={mejor.SILUETA:.3f}, "
            f"ARI medio={np.mean([x['ARI_FRENTE_MODELO'] for x in estabilidad]):.3f}"
        )
        print(perfil.to_string(index=False))

        return (
            pipeline,
            resultado,
            perfil,
            evaluacion,
            pd.DataFrame(estabilidad),
        )

    (
        modelo_historico,
        segmentos_historicos,
        perfil_historico,
        evaluacion_historica,
        estabilidad_historica,
    ) = entrenar_segmentador(
        calcular_rfm(CORTE_HISTORICO),
        "historico",
    )

    (
        modelo_cierre,
        segmentos_cierre,
        perfil_cierre,
        evaluacion_cierre,
        estabilidad_cierre,
    ) = entrenar_segmentador(
        calcular_rfm(FIN_EXCLUSIVO),
        "cierre",
    )

    # Incluir en la salida general los perfiles sin compras.
    segmentacion_final = clientes[["ID_CLIENTE"]].merge(
        segmentos_cierre,
        on="ID_CLIENTE",
        how="left",
        validate="one_to_one",
    )
    segmentacion_final["SEGMENTO"] = (
        segmentacion_final.SEGMENTO.fillna("Sin compras registradas")
    )

    print("Segmentación al cierre:")
    print(segmentacion_final.head().to_string(index=False))
    # Clasificar con información disponible antes de cada campaña.
    asignaciones = []

    campanas_evaluables = campanas[
        campanas.FECHA_INICIO.ge(CORTE_HISTORICO)
    ].copy()

    for _, campana in campanas_evaluables.iterrows():
        previo = calcular_rfm(campana.FECHA_INICIO)

        if previo.empty:
            continue

        previo["SEGMENTO_PREVIO"] = [
            f"S{int(c) + 1}"
            for c in modelo_historico.predict(transformar_rfm(previo))
        ]
        previo["ID_CAMPANA"] = campana.ID_CAMPANA

        asignaciones.append(
            previo[["ID_CLIENTE", "ID_CAMPANA", "SEGMENTO_PREVIO"]]
        )

    asignaciones = (
        pd.concat(asignaciones, ignore_index=True)
        if asignaciones else
        pd.DataFrame(columns=[
            "ID_CLIENTE", "ID_CAMPANA", "SEGMENTO_PREVIO"
        ])
    )

    historico = respuestas[
        respuestas.ID_CAMPANA.isin(campanas_evaluables.ID_CAMPANA)
    ].merge(
        asignaciones,
        on=["ID_CLIENTE", "ID_CAMPANA"],
        how="left",
        validate="one_to_one",
    )

    historico["SEGMENTO_PREVIO"] = (
        historico.SEGMENTO_PREVIO.fillna("Sin historial previo")
    )

    historico = historico.merge(
        campanas[[
            "ID_CAMPANA",
            "NOMBRE_CAMPANA",
            "OBJETIVO_INMEDIATO",
            "PRODUCTO_CATEGORIA",
            "TIPO_INCENTIVO",
            "CANAL_PRINCIPAL",
        ]],
        on="ID_CAMPANA",
        validate="many_to_one",
    )

    # Ingresos de todos los pedidos atribuibles aceptados.
    ingresos_cliente_campana = (
        pedidos_validos[
            pedidos_validos.TIPO_ATRIBUCION.isin(["Confirmada", "Declarada"])
            & pedidos_validos.ID_CAMPANA_ATRIBUIDA.notna()
        ]
        .groupby(["ID_CLIENTE", "ID_CAMPANA_ATRIBUIDA"])
        .MONTO_NETO.sum()
        .rename("INGRESOS_ATRIBUIBLES")
        .reset_index()
        .rename(columns={"ID_CAMPANA_ATRIBUIDA": "ID_CAMPANA"})
    )

    historico = historico.merge(
        ingresos_cliente_campana,
        on=["ID_CLIENTE", "ID_CAMPANA"],
        how="left",
        validate="one_to_one",
    )

    historico["INGRESOS_ATRIBUIBLES"] = (
        historico.INGRESOS_ATRIBUIBLES.fillna(0)
    )

    def dividir(numerador, denominador):
        return numerador / denominador if denominador > 0 else np.nan

    def resumir_respuestas(tabla, claves):
        registros = []

        for llave, grupo in tabla.groupby(claves, dropna=False):
            if not isinstance(llave, tuple):
                llave = (llave,)

            expuestos = grupo[grupo.EXPUESTO_IDENTIFICABLE]
            interactuantes = expuestos[expuestos.INTERACTUO]
            compradores = expuestos[
                expuestos.COMPRO
                & expuestos.TIPO_ATRIBUCION.isin(["Confirmada", "Declarada"])
            ]

            n = expuestos.ID_CLIENTE.nunique()
            ni = interactuantes.ID_CLIENTE.nunique()
            nc = compradores.ID_CLIENTE.nunique()

            compradores_interactuantes = compradores[
                compradores.INTERACTUO
            ].ID_CLIENTE.nunique()

            ingresos = compradores.INGRESOS_ATRIBUIBLES.sum()
            tasa = dividir(nc, n)

            # Intervalo Wilson descriptivo para evitar privilegiar pocos casos.
            if n:
                z = 1.96
                centro = (tasa + z*z/(2*n)) / (1 + z*z/n)
                radio = (
                    z * np.sqrt(tasa*(1-tasa)/n + z*z/(4*n*n))
                    / (1 + z*z/n)
                )
                inferior, superior = centro-radio, centro+radio
            else:
                inferior, superior = np.nan, np.nan

            fila = dict(zip(claves, llave))
            fila.update({
                "EXPUESTOS": n,
                "INTERACTUANTES": ni,
                "CONSULTANTES": expuestos.loc[
                    expuestos.CONSULTO, "ID_CLIENTE"
                ].nunique(),
                "COMPRADORES": nc,
                "TASA_INTERACCION": dividir(ni, n),
                "TASA_CONVERSION": tasa,
                "CONVERSION_INTERACTUANTES": dividir(
                    compradores_interactuantes, ni
                ),
                "INGRESOS_ATRIBUIBLES": ingresos,
                "INGRESO_POR_EXPUESTO": dividir(ingresos, n),
                "CONVERSION_LIMITE_INFERIOR": inferior,
                "CONVERSION_LIMITE_SUPERIOR": superior,
                "SUFICIENCIA": (
                    "Suficiente para comparación exploratoria"
                    if n >= MIN_EXPUESTOS and nc >= MIN_COMPRADORES
                    else "Datos insuficientes"
                ),
            })
            registros.append(fila)

        return pd.DataFrame(registros)

    afinidad = resumir_respuestas(
        historico,
        [
            "SEGMENTO_PREVIO",
            "ID_CAMPANA",
            "NOMBRE_CAMPANA",
            "OBJETIVO_INMEDIATO",
            "PRODUCTO_CATEGORIA",
            "TIPO_INCENTIVO",
            "CANAL_PRINCIPAL",
        ],
    )

    print("Afinidad histórica:")
    print(afinidad.head(10).to_string(index=False))

    # FP-Growth: una transacción = una relación cliente–campaña.
    # No incluir ID de campaña, pedido ni datos posteriores como antecedentes.
    transacciones = []

    for _, fila in historico[
        historico.EXPUESTO_IDENTIFICABLE
    ].iterrows():
        transaccion = [
            f"SEGMENTO={fila.SEGMENTO_PREVIO}",
            f"PRODUCTO={fila.PRODUCTO_CATEGORIA}",
            f"INCENTIVO={fila.TIPO_INCENTIVO}",
            f"CANAL_CAMPANA={fila.CANAL_PRINCIPAL}",
            f"OBJETIVO={fila.OBJETIVO_INMEDIATO}",
            "COMPRA=SI" if fila.COMPRO else "COMPRA=NO",
        ]
        transacciones.append(transaccion)

    reglas_compra = pd.DataFrame()
    itemsets_export = pd.DataFrame()

    if transacciones and TIENE_MLXTEND:
        codificador = TransactionEncoder()
        matriz = pd.DataFrame(
            codificador.fit(transacciones).transform(transacciones),
            columns=codificador.columns_,
            dtype=bool,
        )

        itemsets = fpgrowth(
            matriz,
            min_support=SOPORTE_MINIMO,
            use_colnames=True,
            max_len=4,
        )

        if not itemsets.empty:
            reglas = association_rules(
                itemsets,
                num_itemsets=len(matriz),
                metric="confidence",
                min_threshold=CONFIANZA_MINIMA,
            )

            if not reglas.empty:
                seleccion = reglas[
                    reglas.consequents.eq(frozenset({"COMPRA=SI"}))
                    & reglas.lift.ge(LIFT_MINIMO)
                    & reglas.antecedents.map(
                        lambda items: any(
                            item.startswith("SEGMENTO=") for item in items
                        )
                    )
                    & reglas.antecedents.map(
                        lambda items: not any(
                            item.startswith("COMPRA=") for item in items
                        )
                    )
                ].copy()

                reglas_compra = seleccion[[
                    "antecedents", "consequents",
                    "support", "confidence", "lift"
                ]].sort_values(
                    ["lift", "support"], ascending=False
                )

                for columna in ["antecedents", "consequents"]:
                    reglas_compra[columna] = reglas_compra[columna].map(
                        lambda items: " + ".join(sorted(items))
                    )

            itemsets_export = itemsets.copy()
            itemsets_export["itemsets"] = itemsets_export.itemsets.map(
                lambda items: " + ".join(sorted(items))
            )

    print("Reglas de compra encontradas:", len(reglas_compra))
    print(reglas_compra.head(15).to_string(index=False))

    if reglas_compra.empty:
        print(
            "No se encontraron reglas con los umbrales establecidos. "
            "No se modificarán para forzar asociaciones."
        )
    indicadores = resumir_respuestas(
        respuestas.merge(
            ingresos_cliente_campana,
            on=["ID_CLIENTE", "ID_CAMPANA"],
            how="left",
            validate="one_to_one",
        ).assign(
            INGRESOS_ATRIBUIBLES=lambda x:
            x.INGRESOS_ATRIBUIBLES.fillna(0)
        ),
        ["ID_CAMPANA"],
    )

    gastos = inversion.assign(
        PAUTA=np.where(
            inversion.TIPO_GASTO.eq("Pauta digital"),
            inversion.MONTO_GASTO,
            0,
        ),
        PRODUCCION=np.where(
            inversion.TIPO_GASTO.eq("Producción"),
            inversion.MONTO_GASTO,
            0,
        ),
    ).groupby("ID_CAMPANA").agg(
        GASTO_TOTAL=("MONTO_GASTO", "sum"),
        GASTO_PAUTA=("PAUTA", "sum"),
        GASTO_PRODUCCION=("PRODUCCION", "sum"),
    ).reset_index()

    indicadores = (
        campanas.merge(
            indicadores, on="ID_CAMPANA", how="left", validate="one_to_one"
        )
        .merge(
            gastos, on="ID_CAMPANA", how="left", validate="one_to_one"
        )
    )

    indicadores["ROAS"] = (
        indicadores.INGRESOS_ATRIBUIBLES
        / indicadores.GASTO_PAUTA.replace(0, np.nan)
    )

    indicadores["MODALIDAD_PAUTA"] = np.where(
        indicadores.GASTO_PAUTA.gt(0), "Pagada", "Orgánica"
    )

    def normalizar(serie):
        minimo, maximo = serie.min(), serie.max()
        if pd.isna(minimo) or pd.isna(maximo):
            return pd.Series(np.nan, index=serie.index)
        if np.isclose(minimo, maximo):
            return pd.Series(0.5, index=serie.index)
        return (serie - minimo) / (maximo - minimo)

    rankings = []

    for modalidad, grupo in indicadores.groupby("MODALIDAD_PAUTA"):
        candidatos = grupo[
            grupo.OBJETIVO_INMEDIATO.eq("Conversión")
            & grupo.EXPUESTOS.ge(MIN_EXPUESTOS)
            & grupo.COMPRADORES.ge(MIN_COMPRADORES)
        ].copy()

        # Un ranking requiere al menos dos alternativas comparables.
        if len(candidatos) < 2:
            continue

        pesos = {
            "TASA_CONVERSION": 0.40,
            "INGRESO_POR_EXPUESTO": 0.20,
            "TASA_INTERACCION": 0.10,
        }
        if modalidad == "Pagada":
            pesos["ROAS"] = 0.30

        suma_pesos = sum(pesos.values())
        candidatos["IDC_0_100"] = 0.0

        for indicador, peso in pesos.items():
            candidatos["IDC_0_100"] += (
                100 * peso / suma_pesos
                * normalizar(candidatos[indicador])
            )

        candidatos = candidatos.sort_values(
            ["IDC_0_100", "EXPUESTOS"], ascending=False
        ).reset_index(drop=True)

        candidatos["POSICION"] = np.arange(1, len(candidatos)+1)
        rankings.append(candidatos)

    ranking = (
        pd.concat(rankings, ignore_index=True)
        if rankings else pd.DataFrame()
    )

    # Hasta 10 por modalidad. No se completan puestos artificialmente.
    top10 = (
        ranking[ranking.POSICION.le(10)].copy()
        if not ranking.empty else ranking.copy()
    )

    # Recomendaciones de dos niveles con umbrales excluyentes.
    # La selección de K-means y el cálculo del ranking IDC no se modifican.
    # Las ideas creativas se incorporan a la salida como atributos declarados
    # de planificación, sin alterar ninguna métrica histórica.
    columnas_creativas = [
        "CONCEPTO_CREATIVO_PROPUESTO", "MENSAJE_PROPUESTO",
        "TRATAMIENTO_VISUAL_PROPUESTO", "FORMATO_RECOMENDADO",
        "CTA_PROPUESTO", "SECUENCIA_DIFUSION_PROPUESTA",
    ]
    # Verificar que la tabla de ideas tenga una fila por campaña.
    if ideas.ID_CAMPANA.isna().any() or not ideas.ID_CAMPANA.is_unique:
        raise ValueError("03_Ideas_Propuestas: ID_CAMPANA vacío o duplicado")
    sin_campana = set(ideas.ID_CAMPANA) - set(campanas.ID_CAMPANA)
    if sin_campana:
        raise ValueError(f"Ideas con campaña inexistente: {sin_campana}")
    creativos_disponibles = [x for x in columnas_creativas if x in ideas.columns]

    recomendaciones = pd.DataFrame()
    recomendaciones_principales = pd.DataFrame()
    recomendaciones_secundarias = pd.DataFrame()
    if not afinidad.empty:
        elegibles = afinidad.loc[
            afinidad.OBJETIVO_INMEDIATO.eq("Conversión")
        ].copy()
        condicion_principal = (
            elegibles.EXPUESTOS.ge(MIN_EXPUESTOS)
            & elegibles.COMPRADORES.ge(MIN_COMPRADORES)
        )
        condicion_secundaria = (
            elegibles.EXPUESTOS.ge(MIN_EXPUESTOS_SECUNDARIA)
            & elegibles.COMPRADORES.ge(MIN_COMPRADORES_SECUNDARIA)
            & ~condicion_principal
        )
        elegibles["TIPO_RECOMENDACION"] = np.select(
            [condicion_principal, condicion_secundaria],
            ["Principal", "Secundaria"],
            default="No elegible"
        )
        elegibles = elegibles.loc[
            elegibles.TIPO_RECOMENDACION.ne("No elegible")
        ].copy()
        if not elegibles.empty:
            elegibles["NIVEL_EVIDENCIA"] = elegibles.TIPO_RECOMENDACION.map({
                "Principal": "Cumple umbrales principales",
                "Secundaria": "Evidencia exploratoria, menor soporte"
            })
            elegibles["PRIORIDAD_ORDEN"] = elegibles.TIPO_RECOMENDACION.map({
                "Principal": 1, "Secundaria": 2
            })
            elegibles = elegibles.merge(
                ideas[["ID_CAMPANA"] + creativos_disponibles],
                on="ID_CAMPANA", how="left", validate="many_to_one"
            )
            # Ordenar por criterio conservador de conversión y por ingreso/expuesto.
            elegibles = elegibles.sort_values(
                ["SEGMENTO_PREVIO", "PRIORIDAD_ORDEN",
                 "CONVERSION_LIMITE_INFERIOR", "INGRESO_POR_EXPUESTO",
                 "COMPRADORES", "ID_CAMPANA"],
                ascending=[True, True, False, False, False, True],
                kind="stable"
            )
            elegibles["ORDEN_EN_NIVEL"] = (
                elegibles.groupby(["SEGMENTO_PREVIO", "TIPO_RECOMENDACION"])
                .cumcount() + 1
            )
            elegibles["RECOMENDACION"] = elegibles.apply(
                lambda r: (
                    f"Para {r.SEGMENTO_PREVIO}, evaluar {r.PRODUCTO_CATEGORIA} "
                    f"por {r.CANAL_PRINCIPAL}, con incentivo "
                    f"'{r.TIPO_INCENTIVO}'. "
                    f"Nivel: {r.TIPO_RECOMENDACION.lower()}. "
                    f"Sustento: {int(r.EXPUESTOS)} exposiciones identificables, "
                    f"{int(r.COMPRADORES)} compradores; "
                    f"conversión {r.TASA_CONVERSION:.1%}."
                ), axis=1
            )
            elegibles["INTERPRETACION"] = np.where(
                elegibles.TIPO_RECOMENDACION.eq("Principal"),
                "Asociación histórica con soporte mínimo establecido; no causalidad",
                "Señal exploratoria; validar antes de invertir o generalizar"
            )
            # Conservar TODAS las alternativas elegibles en el Excel.
            # El dashboard podrá mostrar solo las primeras 3 de cada nivel.
            recomendaciones = elegibles.reset_index(drop=True)
            recomendaciones_principales = recomendaciones.loc[
                recomendaciones.TIPO_RECOMENDACION.eq("Principal")
            ].copy()
            recomendaciones_secundarias = recomendaciones.loc[
                recomendaciones.TIPO_RECOMENDACION.eq("Secundaria")
            ].copy()

    print("Recomendaciones principales:", len(recomendaciones_principales))
    print("Recomendaciones secundarias:", len(recomendaciones_secundarias))

    print("Indicadores de campañas:")
    print(indicadores[[
        "ID_CAMPANA", "NOMBRE_CAMPANA", "OBJETIVO_INMEDIATO",
        "EXPUESTOS", "COMPRADORES", "TASA_CONVERSION",
        "INGRESOS_ATRIBUIBLES", "MODALIDAD_PAUTA", "ROAS",
    ]].to_string(index=False))

    print("Ranking comercial por modalidad:")
    if not top10.empty:
        print(top10[[
            "MODALIDAD_PAUTA", "POSICION", "ID_CAMPANA",
            "NOMBRE_CAMPANA", "IDC_0_100",
        ]].to_string(index=False))
    else:
        print("No hay suficientes campañas elegibles para el ranking.")

    print("Recomendaciones históricas:")
    print(recomendaciones.to_string(index=False))

    # -----------------------------------------------------------------------------
    # CARACTERÍSTICAS PUBLICITARIAS Y PATRONES EXPLORATORIOS
    # -----------------------------------------------------------------------------
    # Métricas de publicaciones: no suponer identificabilidad de visitantes por persona
    # ni atribuir pedidos a una historia/reel si no existe ID_PUBLICACION en respuesta.
    publicaciones_relacionadas = publicaciones[publicaciones.ID_CAMPANA.notna()].copy()
    publicaciones_relacionadas['INTERACCIONES_CONTENIDO'] = publicaciones_relacionadas[
        ['ME_GUSTA','COMENTARIOS','COMPARTIDOS','GUARDADOS','CLICS_ENLACE','RESPUESTAS_MENSAJES']
    ].apply(pd.to_numeric, errors='coerce').fillna(0).sum(axis=1)

    formatos_publicados = publicaciones_relacionadas.groupby(
        ['ID_CAMPANA','CANAL','FORMATO','TIPO_CONTENIDO'], dropna=False
    ).agg(
        PUBLICACIONES=('ID_PUBLICACION','nunique'),
        ALCANCE_SUMADO=('ALCANCE_TOTAL','sum'),
        IMPRESIONES=('IMPRESIONES_TOTAL','sum'),
        INTERACCIONES_CONTENIDO=('INTERACCIONES_CONTENIDO','sum'),
    ).reset_index()
    # No sumar alcance como usuarios únicos: el mismo usuario puede ver varias piezas.
    resumen_publicaciones = publicaciones_relacionadas.groupby('ID_CAMPANA').agg(
        PUBLICACIONES_VINCULADAS=('ID_PUBLICACION','nunique'),
        IMPRESIONES_AGREGADAS=('IMPRESIONES_TOTAL','sum'),
        INTERACCIONES_CONTENIDO_AGREGADAS=('INTERACCIONES_CONTENIDO','sum'),
    ).reset_index()

    # Incorporar los campos de planificación a la vista de características por campaña.
    columnas_ideas = ['ID_CAMPANA'] + [x for x in ideas.columns if x != 'ID_CAMPANA']
    caracteristicas = indicadores.merge(
        resumen_publicaciones, on='ID_CAMPANA', how='left', validate='one_to_one'
    ).merge(ideas[columnas_ideas], on='ID_CAMPANA', how='left', validate='one_to_one')

    if 'NOMBRE_CAMPANA_x' in caracteristicas.columns and 'NOMBRE_CAMPANA_y' in caracteristicas.columns:
        caracteristicas['NOMBRE_CAMPANA'] = caracteristicas['NOMBRE_CAMPANA_x']
        caracteristicas = caracteristicas.drop(columns=['NOMBRE_CAMPANA_x','NOMBRE_CAMPANA_y'])

    # Anexar IDC solamente como salida calculada, jamás como campo de entrada.
    if not ranking.empty:
        caracteristicas = caracteristicas.merge(
            ranking[['ID_CAMPANA','IDC_0_100','POSICION']],
            on='ID_CAMPANA', how='left', validate='one_to_one'
        )
    else:
        caracteristicas['IDC_0_100'] = np.nan
        caracteristicas['POSICION'] = np.nan

    # Rasgos comparables para identificar coincidencias en campañas de mejor resultado.
    # Priorizar atributos originales: objetivo, producto, canal, incentivo, público, temporada.
    rasgos = ['CANAL_PRINCIPAL','PUBLICO_PLANIFICADO','PRODUCTO_CATEGORIA',
              'TIPO_INCENTIVO','TEMPORADA','MODALIDAD']
    pub_top = caracteristicas[caracteristicas.IDC_0_100.notna()].copy()
    pub_top['GRUPO_DESEMPENO'] = np.where(pub_top.POSICION.le(3),'Top 3 de su modalidad',
                                          'Resto de campañas elegibles')
    patrones = []
    for modalidad, grupo in pub_top.groupby('MODALIDAD_PAUTA'):
        for campo in rasgos:
            if campo not in grupo.columns:
                continue
            for valor, subconjunto in grupo.groupby(campo,dropna=False):
                n = len(subconjunto)
                top = int(subconjunto.POSICION.le(3).sum())
                patrones.append({
                    'MODALIDAD_PAUTA':modalidad,
                    'CARACTERISTICA':campo,
                    'VALOR':str(valor),
                    'N_CAMPANAS':n,
                    'N_TOP_3':top,
                    'FRACCION_TOP3':top/n if n else np.nan,
                    'IDC_PROMEDIO':subconjunto.IDC_0_100.mean(),
                    'CONVERSION_PROMEDIO_NO_PONDERADA':subconjunto.TASA_CONVERSION.mean(),
                    'ADVERTENCIA':'Asociación descriptiva, no evidencia causal; N pequeño'
                })
    patrones_caracteristicas = pd.DataFrame(patrones)

    # Evaluación por segmento con dimensiones históricamente registradas.
    afinidad_enriquecida = afinidad.merge(
        campanas[['ID_CAMPANA']+[c for c in ['PUBLICO_PLANIFICADO','TEMPORADA','MODALIDAD'] if c in campanas.columns]],
        on='ID_CAMPANA', how='left', validate='many_to_one'
    ) if not afinidad.empty else afinidad.copy()

    # Vista por segmento/campaña con planificación creativa asociada.
    # El vínculo es por campaña, nunca atribuye compras a publicaciones individuales.
    if not afinidad_enriquecida.empty:
        afinidad_enriquecida = afinidad_enriquecida.merge(
            ideas[["ID_CAMPANA"] + creativos_disponibles],
            on="ID_CAMPANA", how="left", validate="many_to_one"
        )

    # Resumen auditable de segmentación (cada corte da etiquetas independientes).
    resumen_kmeans = pd.DataFrame([
        {'MODELO':'historico','CORTE_EXCLUSIVO':str(CORTE_HISTORICO.date()),
         'CLIENTES_KMEANS':len(segmentos_historicos), 'K':perfil_historico.shape[0],
         'SILUETA':evaluacion_historica.loc[evaluacion_historica.K.eq(len(perfil_historico)),'SILUETA'].iloc[0]},
        {'MODELO':'cierre','CORTE_EXCLUSIVO':str(FIN_EXCLUSIVO.date()),
         'CLIENTES_KMEANS':len(segmentos_cierre), 'K':perfil_cierre.shape[0],
         'SILUETA':evaluacion_cierre.loc[evaluacion_cierre.K.eq(len(perfil_cierre)),'SILUETA'].iloc[0]},
    ])

    print('Patrones descriptivos:', len(patrones_caracteristicas))

    parametros = {
        "periodo": "2025",
        "semilla": SEMILLA,
        "corte_historico_exclusivo": str(CORTE_HISTORICO),
        "corte_cierre_exclusivo": str(FIN_EXCLUSIVO),
        "variables_kmeans": VARIABLES_RFM,
        "transformacion": "log1p + StandardScaler",
        "seleccion_k": "Mayor silueta entre K elegibles de 2 a 8",
        "min_expuestos": MIN_EXPUESTOS,
        "min_compradores": MIN_COMPRADORES,
        "min_expuestos_secundaria": MIN_EXPUESTOS_SECUNDARIA,
        "min_compradores_secundaria": MIN_COMPRADORES_SECUNDARIA,
        "soporte_minimo": SOPORTE_MINIMO,
        "confianza_minima": CONFIANZA_MINIMA,
        "lift_minimo": LIFT_MINIMO,
        "pesos_idc_pagadas": {
            "conversion": 0.40,
            "roas": 0.30,
            "ingreso_por_expuesto": 0.20,
            "interaccion": 0.10,
        },
        "idc_organicas": "Redistribución proporcional, excluyendo ROAS",
        "normalizacion_idc": "Min-max dentro de cada modalidad",
        "alcance_resultados": (
            "Evaluación técnica con base adaptada y sintética; "
            "no representa validación externa de eficacia comercial."
        ),
        "mlxtend_disponible": TIENE_MLXTEND,
        "restriccion_formatos": (
            "No atribuir compras a historia/reel/publicación "
            "cuando solo existe código de campaña."
        ),
    }

    (CARPETA / "parametros.json").write_text(
        json.dumps(parametros, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    tablas = {
        "Resumen_entrada": resumen_entrada,
        "Resumen_KMeans": resumen_kmeans,
        "Segmentacion_cierre": segmentacion_final,
        "Perfil_cierre": perfil_cierre,
        "Evaluacion_K_cierre": evaluacion_cierre,
        "Estabilidad_cierre": estabilidad_cierre,
        "Segmentacion_junio": segmentos_historicos,
        "Perfil_junio": perfil_historico,
        "Evaluacion_K_junio": evaluacion_historica,
        "Estabilidad_junio": estabilidad_historica,
        "Respuesta_historica": historico,
        "Afinidad_historica": afinidad,
        "Reglas_compra": reglas_compra,
        "Itemsets": itemsets_export,
        "Indicadores_campanas": indicadores,
        "Ranking_comercial": ranking,
        "Top10_modalidad": top10,
        "Recomendaciones": recomendaciones,
        "Recom_Principales": recomendaciones_principales,
        "Recom_Secundarias": recomendaciones_secundarias,
        "Caracteristicas_campanas": caracteristicas,
        "Patrones_caracteristicas": patrones_caracteristicas,
        "Formatos_publicados": formatos_publicados,
        "Afinidad_enriquecida": afinidad_enriquecida,
    }


    # Agregar variables calculadas y datos de origen para futuras visualizaciones.
    ruta_excel = CARPETA / 'Resultados_Dulceverso_Integrado_2025.xlsx'
    with pd.ExcelWriter(ruta_excel, engine='xlsxwriter') as writer:
        libro = writer.book
        formato_cabecera = libro.add_format({'bold':True,'font_color':'white','bg_color':'#203D60',
                                             'text_wrap':True,'valign':'vcenter'})
        formato_alerta = libro.add_format({'font_color':'#974B00','text_wrap':True})
        for nombre, tabla in tablas.items():
            tabla = tabla.replace([np.inf,-np.inf],np.nan)
            tabla.to_excel(writer, sheet_name=nombre[:31], index=False)
            hoja = writer.sheets[nombre[:31]]
            hoja.freeze_panes(1,1)
            hoja.set_row(0,38)
            for j,col in enumerate(tabla.columns):
                hoja.write(0,j,col,formato_cabecera)
                hoja.set_column(j,j,min(42,max(15,len(str(col))+2)))
            if len(tabla.columns):
                hoja.autofilter(0,0,max(1,len(tabla)),len(tabla.columns)-1)
    for nombre in ['Segmentacion_cierre','Perfil_cierre','Segmentacion_junio','Perfil_junio',
                   'Indicadores_campanas','Ranking_comercial','Afinidad_historica',
                   'Afinidad_enriquecida','Patrones_caracteristicas','Caracteristicas_campanas',
                   'Recomendaciones','Recom_Principales','Recom_Secundarias']:
        tablas[nombre].to_csv(CARPETA / f'{nombre}.csv',index=False,encoding='utf-8-sig')
    control = {
       'archivo_publicitario':str(archivo_publicidad),
       'archivo_comercial':str(archivo_comercial),
       'periodo':'2025',
       'hojas_entrada':{'publicidad':HOJAS_PUBLICIDAD,'comercial':HOJAS_COMERCIAL},
       'filas_entrada':{n:len(t) for n,t in datos.items()},
       'campanas':len(campanas),'publicaciones':len(publicaciones),
       'publicaciones_sin_campana':int(publicaciones.ID_CAMPANA.isna().sum()),
       'modelo_historico_k':len(perfil_historico),'modelo_cierre_k':len(perfil_cierre),
       'mlxtend_disponible':TIENE_MLXTEND,
       'recomendaciones_principales':len(recomendaciones_principales),
       'recomendaciones_secundarias':len(recomendaciones_secundarias),
       'observacion':'Datos adaptados y sintéticos. Ideas creativas reconstruidas NO son evidencia de ejecución.',
       'advertencia_formatos':'No inferir conversión individual por Reel/Historia/Publicación sin vínculo explícito.'
    }
    (CARPETA/'control_ejecucion.json').write_text(json.dumps(control,ensure_ascii=False,indent=2),encoding='utf-8')
    (CARPETA/'LEEME.txt').write_text(
        'RESULTADOS DULCEVERSO 2025\n'
        'Dos archivos de entrada: publicidad (3 hojas) y comercial (5 hojas).\n'
        'Las 7 entidades originales y la configuración RFM/K-means/IDC fueron conservadas.\n'
        'Los grupos S1-S6 históricos y los del cierre tienen entrenamientos independientes.\n'
        'Los campos de planificación creativa se incorporan al análisis de campañas.\n'
        'La tabla Patrones_caracteristicas contiene asociaciones descriptivas con pocos casos; no causalidad.\n'
        'No se atribuyen ventas por formato de publicación.\n'
        'Las métricas proceden de una base adaptada y sintética y no prueban eficacia comercial real.\n',
        encoding='utf-8'
    )
    ruta_zip = shutil.make_archive(str(CARPETA.parent/(CARPETA.name+'_resultados')),'zip',CARPETA)
    print('\nPROCESAMIENTO TERMINADO')
    print('Resultados Excel:',ruta_excel)
    print('Resultados ZIP:',ruta_zip)
    print('K histórico:',len(perfil_historico),'| K cierre:',len(perfil_cierre))
    return ruta_excel, Path(ruta_zip)

def main():
    parser = argparse.ArgumentParser(description='Procesar campañas Dulceverso y entrenar K-means')
    parser.add_argument('--publicidad',required=True,help='Archivo Excel base publicitaria, 3 hojas')
    parser.add_argument('--comercial',required=True,help='Archivo Excel comercial, 5 hojas')
    parser.add_argument('--salida',default='Resultados_Dulceverso',help='Carpeta de salida')
    args = parser.parse_args()
    ejecutar(args.publicidad,args.comercial,args.salida)

if __name__=='__main__':
    main()
