-- =============================================================================
-- staging.hogares
-- -----------------------------------------------------------------------------
-- Colapsa raw.enfiho (6 928 personas × 584 vars) a un registro por HOGAR,
-- recodifica los skip patterns del cuestionario y binariza la respuesta.
--
-- DECISIONES IMPLEMENTADAS (todas documentadas en config/config.yaml):
--
--   1. COLAPSO PERSONA -> HOGAR
--      La respuesta solo está poblada en la fila de la persona jefa
--      (verificado: 2 321 de 2 321, sin excepciones).
--
--   2. SKIP PATTERNS  (16 variables)
--      Sus NULL NO son datos perdidos: son preguntas condicionales que el
--      cuestionario nunca hizo. El NULL significa "no aplica", no "no sabemos".
--
--      Regla:  CASE WHEN madre = <no_aplica> THEN 0 ELSE hija END
--      NUNCA COALESCE(hija, 0): eso pondría en 0 a los faltantes GENUINOS.
--      La distinción entre "no aplica" y "no respondió" se PRESERVA.
--
--   3. RESPUESTA BINARIA
--      Umbral del 30% (SUGEF/BCCR), validado empíricamente: el nivel 2 llega
--      a 30,0 y el nivel 3 arranca en 30,1. Corte exacto del INEC.
--
--   4. LIMPIEZA DE NOMBRES
--      TAMAÑO_HOGAR -> tamano_hogar. Fuera eñes: rompen pipelines.
-- =============================================================================

CREATE SCHEMA IF NOT EXISTS staging;

CREATE OR REPLACE VIEW staging.hogares AS

WITH jefes AS (
    SELECT *
    FROM raw.enfiho
    WHERE SD3_PARENTESCO = 1
    -- Guardia contra jefatura compartida. Verificado hoy: no dispara.
    QUALIFY ROW_NUMBER() OVER (PARTITION BY LLAVE_HOGAR_ANONIM ORDER BY NUMERO_LINEA) = 1
),

recodificado AS (
    SELECT
        j.*,

        -- =====================================================================
        -- MÓDULO DE AHORRO   (madre: h4_INGRESO_SUFICIENTE_HOGAR)
        --   1 = No les alcanza, grandes dificultades
        --   2 = No les alcanza, algunas dificultades
        --   3 = Les alcanza, justo
        --   4 = Les alcanza, PUEDEN AHORRAR   <- solo a estos se les pregunta
        --
        -- h5 es la pregunta canónica de financial fragility (Lusardi et al.):
        -- "¿podría cubrir una urgencia de un mes con sus ahorros?"
        -- Para los 1 908 hogares con h4 < 4 la respuesta es 'no' CON CERTEZA.
        -- No es imputación: es explicitar lo que el cuestionario ya dijo.
        --
        -- HALLAZGO: de los 413 hogares con h4=4, los 77 que NO cubren una
        -- urgencia tienen 18,2% de sobreendeudamiento (la tasa más alta de la
        -- muestra) vs 8,6% de los que sí. Fragilidad enmascarada.
        -- =====================================================================
        CASE WHEN j.h4_INGRESO_SUFICIENTE_HOGAR < 4 THEN 0
             ELSE j.h5_AHORRO_SUFICIENTE_HOGAR END          AS ahorro_cubre_urgencia,

        -- 87 faltantes genuinos: ahorran pero no dijeron cuántos meses cubren.
        CASE WHEN j.h4_INGRESO_SUFICIENTE_HOGAR < 4 THEN 0
             ELSE j.h6_COBERTURA_AHORRO_MESES END           AS ahorro_meses_cobertura,

        CASE WHEN j.h4_INGRESO_SUFICIENTE_HOGAR < 4 THEN 0
             ELSE j.h7a_MEDIO_AHORRO_ENTIDADFINAN END       AS ahorro_medio_entfinanciera,
        CASE WHEN j.h4_INGRESO_SUFICIENTE_HOGAR < 4 THEN 0
             ELSE j.h7b_MEDIO_AHORRO_EFECTIVO END           AS ahorro_medio_efectivo,
        CASE WHEN j.h4_INGRESO_SUFICIENTE_HOGAR < 4 THEN 0
             ELSE j.h7c_MEDIO_AHORRO_FAM_CONOCIDOS END      AS ahorro_medio_familiares,
        CASE WHEN j.h4_INGRESO_SUFICIENTE_HOGAR < 4 THEN 0
             ELSE j.h7d_MEDIO_AHORRO_COMPRAACTIVOS END      AS ahorro_medio_activos,
        CASE WHEN j.h4_INGRESO_SUFICIENTE_HOGAR < 4 THEN 0
             ELSE j.h7e_MEDIO_AHORRO_OTROMEDIO END          AS ahorro_medio_otro,

        -- =====================================================================
        -- SEGURO DE AUTOMÓVIL   (madre: V18LR_TENENCIA_VEHICULOS)
        -- El filtro es "algún vehículo" (incluye moto/cuadraciclo/lancha),
        -- no "carro". De 1 172 con vehículo, los 1 172 respondieron.
        -- =====================================================================
        CASE WHEN j.V18LR_TENENCIA_VEHICULOS = 0 THEN 0
             ELSE j.v29a_TENENCIA_SEGURO_AUTOMOVIL END      AS seguro_automovil,

        -- =====================================================================
        -- TARJETAS DE CRÉDITO   (madre: PA1_TENENCIA_TARJ_CRED_EF_HOG)
        -- 1 820 sin tarjeta -> 0 (información dura)
        --   102 CON tarjeta que no dijeron cuántas -> NULL genuino (preservado)
        --   141 CON tarjeta que no dijeron tipo de pago -> NULL genuino
        -- Un COALESCE ciego afirmaría que tienen cero tarjetas: sería FALSO.
        -- =====================================================================
        CASE WHEN j.PA1_TENENCIA_TARJ_CRED_EF_HOG = 0 THEN 0
             ELSE j.p1a_CANTIDAD_TARJETAS_CREDITO END       AS tarjetas_cantidad,
        CASE WHEN j.PA1_TENENCIA_TARJ_CRED_EF_HOG = 0 THEN 0
             ELSE j.p1b_TARJETAS_CREDITO_ENUSO END          AS tarjetas_en_uso,
        CASE WHEN j.PA1_TENENCIA_TARJ_CRED_EF_HOG = 0 THEN 0
             ELSE j.p1e_TIPO_PAGO_TARJCRED END              AS tarjetas_tipo_pago,

        -- TARJETA DE CASA COMERCIAL   (madre: PA2)
        CASE WHEN j.PA2_TENENCIA_TCRED_COMERCIO_HOG = 0 THEN 0
             ELSE j.p2e_TIPO_PAGO_CASASCOMERCIO END         AS tcomercio_tipo_pago,

        -- SOLICITUDES RECHAZADAS   (madre: f1_SOLICITUD_PRESTAMO)
        -- Skip perfecto: 0 faltantes genuinos.
        CASE WHEN j.f1_SOLICITUD_PRESTAMO = 0 THEN 0
             ELSE j.f2_CANTIDAD_SOLICITUD_RECHA END         AS solicitudes_rechazadas,

        -- =====================================================================
        -- ===== SKIP PATTERNS DETECTADOS EN LA SEGUNDA PASADA =================
        -- =====================================================================

        -- HIPOTECA ADICIONAL   (madre: TENENCIA_VIV_AGRUP)
        -- Cadena de skip de DOS niveles:
        --   no es dueño -> v30 (¿compró con crédito?) = NULL -> v44 = NULL
        -- Un hogar que alquila no puede tener una hipoteca adicional sobre una
        -- vivienda que no posee. 749 NULL -> 0.
        -- TENENCIA_VIV_AGRUP: 1=propia, 2=pagando a plazos, 3=alquilada/otros
        CASE WHEN j.TENENCIA_VIV_AGRUP >= 3 THEN 0
             ELSE j.v44_HIPOTECA_ADICIONAL END              AS hipoteca_adicional,

        -- JEFATURA COMPARTIDA   (madre: MIEMBROS_HOGAR)
        -- 358 hogares unipersonales: no se puede compartir la jefatura con
        -- nadie -> 0. Quedan ~88 faltantes genuinos en hogares de 2+ miembros.
        CASE WHEN j.MIEMBROS_HOGAR = 1 THEN 0
             ELSE j.R4a_JEFATURA_COMPARTIDA END             AS jefatura_compartida,

        -- USO DE APP BANCARIA   (madre: aa1_TENENCIA_CUENTA_BANCARIA_HOG)
        -- 192 sin cuenta -> 0 (sin cuenta no hay app).
        -- Quedan 222 faltantes GENUINOS: tienen cuenta y no respondieron.
        CASE WHEN j.aa1_TENENCIA_CUENTA_BANCARIA_HOG = 0 THEN 0
             ELSE j.i1c_USO_APPBANCO END                    AS uso_app_bancaria,

        -- =====================================================================
        -- VARIABLE RESPUESTA
        -- 1,2 -> NoVulnerable  |  3,4,5 -> Sobreendeudamiento
        -- El nivel 5 ("no pagó por otra situación") tiene carga NULL: es
        -- INCUMPLIMIENTO, no carga alta medida. Decisión sustantiva declarada
        -- en config.yaml, con análisis de sensibilidad programado.
        -- =====================================================================
        CASE
            WHEN j.NIVEL_ENDEUDAMIENTO_HOGAR IN (3, 4, 5) THEN 'Sobreendeudamiento'
            WHEN j.NIVEL_ENDEUDAMIENTO_HOGAR IN (1, 2)    THEN 'NoVulnerable'
            ELSE NULL
        END                                                 AS nivel_endeudamiento,

        j.NIVEL_ENDEUDAMIENTO_HOGAR                         AS nivel_endeudamiento_5cat,
        j."TAMAÑO_HOGAR"                                    AS tamano_hogar

    FROM jefes j
)

SELECT * FROM recodificado;
