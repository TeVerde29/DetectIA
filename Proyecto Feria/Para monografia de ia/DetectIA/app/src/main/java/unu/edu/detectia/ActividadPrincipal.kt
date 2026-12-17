package unu.edu.detectia

import android.content.res.Configuration
import android.graphics.Bitmap
import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.content.edit
import androidx.core.graphics.scale
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import com.google.android.material.button.MaterialButton
import com.google.android.material.progressindicator.LinearProgressIndicator
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.roundToInt

/**
 * Actividad principal de DetectIA que gestiona el tema claro/oscuro, el lienzo táctil,
 * el preprocesamiento de dígitos y la visualización de los resultados de predicción.
 */
class ActividadPrincipal : AppCompatActivity() {

    private lateinit var botonAlternarTema: MaterialButton
    private lateinit var lienzoDibujo: LienzoDibujo
    private lateinit var textoSugerenciaLienzo: TextView
    private lateinit var botonLimpiar: MaterialButton
    private lateinit var botonPredecir: MaterialButton

    private lateinit var textoDigitoGanador: TextView
    private lateinit var textoConfianzaGanadora: TextView
    private lateinit var textoTiempoInferencia: TextView
    private lateinit var imagenVistaPrevia28: ImageView

    private lateinit var filasTop3: List<FilaProbabilidadVista>

    private val ejecutorSegundoPlano: ExecutorService = Executors.newSingleThreadExecutor()

    @Volatile
    private var clasificadorOnnx: ClasificadorOnnx? = null
    private var mapaBitsVistaPreviaActual: Bitmap? = null

    private data class FilaProbabilidadVista(
        val rango: Int,
        val textoEtiqueta: TextView,
        val barraProgreso: LinearProgressIndicator,
        val textoPorcentaje: TextView
    )

    /**
     * Inicializa el tema guardado (claro por defecto), configura la vista principal
     * e inicia la carga asíncrona del clasificador de dígitos.
     *
     * @param estadoGuardado Estado previo de la actividad cuando se recrea por el sistema.
     */
    override fun onCreate(estadoGuardado: Bundle?) {
        aplicarTemaGuardado()
        super.onCreate(estadoGuardado)
        enableEdgeToEdge()
        setContentView(R.layout.actividad_principal)

        WindowCompat.getInsetsController(window, window.decorView).isAppearanceLightStatusBars =
            !esTemaOscuroActivo()

        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.raizPrincipal)) { vista, margenes ->
            val barrasSistema = margenes.getInsets(WindowInsetsCompat.Type.systemBars())
            vista.setPadding(
                barrasSistema.left,
                barrasSistema.top,
                barrasSistema.right,
                barrasSistema.bottom
            )
            margenes
        }

        enlazarVistas()
        actualizarBotonTema()
        configurarEventos()
        reiniciarResultados()
        cargarModeloAsync()
    }

    /**
     * Lee la preferencia de tema persistida (modo claro por defecto) y la aplica a la app.
     */
    private fun aplicarTemaGuardado() {
        val preferencias = getSharedPreferences(NOMBRE_PREFERENCIAS, MODE_PRIVATE)
        val usarModoOscuro = preferencias.getBoolean(CLAVE_MODO_OSCURO, false)
        val modoEsperado = if (usarModoOscuro) {
            AppCompatDelegate.MODE_NIGHT_YES
        } else {
            AppCompatDelegate.MODE_NIGHT_NO
        }
        if (AppCompatDelegate.getDefaultNightMode() != modoEsperado) {
            AppCompatDelegate.setDefaultNightMode(modoEsperado)
        }
    }

    /**
     * Comprueba si la configuración actual de recursos corresponde al modo oscuro.
     *
     * @return Verdadero cuando la interfaz se encuentra en modo oscuro.
     */
    private fun esTemaOscuroActivo(): Boolean {
        val mascaraNoche = resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK
        return mascaraNoche == Configuration.UI_MODE_NIGHT_YES
    }

    /**
     * Vincula los componentes visuales del diseño XML con las propiedades de la actividad.
     */
    private fun enlazarVistas() {
        botonAlternarTema = findViewById(R.id.botonAlternarTema)
        lienzoDibujo = findViewById(R.id.lienzoDibujo)
        textoSugerenciaLienzo = findViewById(R.id.textoSugerenciaLienzo)
        botonLimpiar = findViewById(R.id.botonLimpiar)
        botonPredecir = findViewById(R.id.botonPredecir)

        textoDigitoGanador = findViewById(R.id.textoDigitoGanador)
        textoConfianzaGanadora = findViewById(R.id.textoConfianzaGanadora)
        textoTiempoInferencia = findViewById(R.id.textoTiempoInferencia)
        imagenVistaPrevia28 = findViewById(R.id.imagenVistaPrevia28)

        filasTop3 = listOf(
            FilaProbabilidadVista(
                rango = 1,
                textoEtiqueta = findViewById(R.id.textoTop1Etiqueta),
                barraProgreso = findViewById(R.id.barraTop1),
                textoPorcentaje = findViewById(R.id.textoTop1Porcentaje)
            ),
            FilaProbabilidadVista(
                rango = 2,
                textoEtiqueta = findViewById(R.id.textoTop2Etiqueta),
                barraProgreso = findViewById(R.id.barraTop2),
                textoPorcentaje = findViewById(R.id.textoTop2Porcentaje)
            ),
            FilaProbabilidadVista(
                rango = 3,
                textoEtiqueta = findViewById(R.id.textoTop3Etiqueta),
                barraProgreso = findViewById(R.id.barraTop3),
                textoPorcentaje = findViewById(R.id.textoTop3Porcentaje)
            )
        )
    }

    /**
     * Actualiza el icono y la etiqueta del selector superior según el tema activo.
     */
    private fun actualizarBotonTema() {
        if (esTemaOscuroActivo()) {
            botonAlternarTema.setText(R.string.tema_claro)
            botonAlternarTema.setIconResource(R.drawable.ic_modo_claro)
        } else {
            botonAlternarTema.setText(R.string.tema_oscuro)
            botonAlternarTema.setIconResource(R.drawable.ic_modo_oscuro)
        }
    }

    /**
     * Registra los escuchadores para el selector de tema, trazos del lienzo y botones de acción.
     */
    private fun configurarEventos() {
        botonAlternarTema.setOnClickListener {
            alternarTemaVisual()
        }

        lienzoDibujo.alCambiarEstadoDibujo = { tieneContenido ->
            textoSugerenciaLienzo.visibility = if (tieneContenido) View.GONE else View.VISIBLE
        }

        botonLimpiar.setOnClickListener {
            limpiarTodo()
        }

        botonPredecir.setOnClickListener {
            ejecutarPrediccion()
        }
    }

    /**
     * Alterna entre modo claro y modo oscuro guardando la elección del usuario.
     */
    private fun alternarTemaVisual() {
        val nuevoModoOscuro = !esTemaOscuroActivo()
        getSharedPreferences(NOMBRE_PREFERENCIAS, MODE_PRIVATE).edit {
            putBoolean(CLAVE_MODO_OSCURO, nuevoModoOscuro)
        }
        AppCompatDelegate.setDefaultNightMode(
            if (nuevoModoOscuro) AppCompatDelegate.MODE_NIGHT_YES else AppCompatDelegate.MODE_NIGHT_NO
        )
    }

    /**
     * Limpia los trazos del lienzo y restablece los indicadores visuales de resultado.
     */
    private fun limpiarTodo() {
        lienzoDibujo.limpiarLienzo()
        reiniciarResultados()
    }

    /**
     * Carga el clasificador en segundo plano una sola vez al abrir la pantalla.
     */
    private fun cargarModeloAsync() {
        ejecutorSegundoPlano.execute {
            try {
                val clasificadorCargado = ClasificadorOnnx.crearDesdeRecursos(applicationContext)
                if (isFinishing || isDestroyed) {
                    clasificadorCargado.close()
                    return@execute
                }
                clasificadorOnnx = clasificadorCargado
                Log.i(ETIQUETA_LOG, "Detector inicializado correctamente")
                runOnUiThread {
                    if (!isFinishing && !isDestroyed) {
                        botonPredecir.isEnabled = true
                    }
                }
            } catch (excepcion: Exception) {
                Log.e(ETIQUETA_LOG, "Error al inicializar el detector", excepcion)
                runOnUiThread {
                    if (!isFinishing && !isDestroyed) {
                        Toast.makeText(
                            this,
                            R.string.mensaje_error_carga,
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }
            }
        }
    }

    /**
     * Captura el dígito dibujado, lo preprocesa a 28x28 y ejecuta la inferencia en segundo plano.
     */
    private fun ejecutarPrediccion() {
        val clasificadorActivo = clasificadorOnnx
        if (clasificadorActivo == null) {
            Toast.makeText(this, R.string.mensaje_cargando_modelo, Toast.LENGTH_SHORT).show()
            return
        }

        if (!lienzoDibujo.tieneDibujo()) {
            Toast.makeText(this, R.string.mensaje_lienzo_vacio, Toast.LENGTH_SHORT).show()
            return
        }

        val mapaBitsCapturado = lienzoDibujo.capturarMapaBits()
        val fondoClaro = !esTemaOscuroActivo()
        botonPredecir.isEnabled = false

        ejecutorSegundoPlano.execute {
            try {
                val resultadoPreprocesamiento = PreprocesadorDigito.procesarMapaBits(
                    mapaBitsOriginal = mapaBitsCapturado,
                    fondoClaro = fondoClaro
                )
                mapaBitsCapturado.recycle()

                when (resultadoPreprocesamiento) {
                    is ResultadoPreprocesamiento.LienzoVacio -> {
                        runOnUiThread {
                            if (!isFinishing && !isDestroyed) {
                                botonPredecir.isEnabled = true
                                Toast.makeText(
                                    this,
                                    R.string.mensaje_lienzo_vacio,
                                    Toast.LENGTH_SHORT
                                ).show()
                            }
                        }
                    }

                    is ResultadoPreprocesamiento.Exito -> {
                        val resultadoPrediccion = clasificadorActivo.predecirDigito(
                            resultadoPreprocesamiento.bufferPixeles
                        )
                        runOnUiThread {
                            if (!isFinishing && !isDestroyed) {
                                botonPredecir.isEnabled = true
                                mostrarResultadoPrediccion(
                                    resultadoPrediccion,
                                    resultadoPreprocesamiento.mapaBitsVistaPrevia
                                )
                            } else {
                                resultadoPreprocesamiento.mapaBitsVistaPrevia.recycle()
                            }
                        }
                    }
                }
            } catch (excepcion: Exception) {
                Log.e(ETIQUETA_LOG, "Error al analizar el dibujo", excepcion)
                if (!mapaBitsCapturado.isRecycled) {
                    mapaBitsCapturado.recycle()
                }
                runOnUiThread {
                    if (!isFinishing && !isDestroyed) {
                        botonPredecir.isEnabled = true
                        Toast.makeText(
                            this,
                            R.string.mensaje_error_prediccion,
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }
            }
        }
    }

    /**
     * Actualiza la tarjeta de resultados con el dígito ganador, seguridad, tiempo,
     * la miniatura de 28x28 y las barras del Top 3 de probabilidades.
     *
     * @param resultado Salida procesada por el clasificador.
     * @param vistaPrevia28 Imagen centrada de 28x28 píxeles generada por el preprocesador.
     */
    private fun mostrarResultadoPrediccion(
        resultado: ResultadoPrediccion,
        vistaPrevia28: Bitmap
    ) {
        textoDigitoGanador.text = getString(R.string.formato_etiqueta_digito, resultado.digitoGanador)
        textoConfianzaGanadora.text = getString(
            R.string.formato_confianza,
            resultado.confianzaGanadora
        )
        textoTiempoInferencia.text = getString(
            R.string.formato_tiempo_ms,
            resultado.tiempoInferenciaMs
        )

        val vistaPreviaNitida = vistaPrevia28.scale(
            TAMANO_VISTA_PREVIA_PX,
            TAMANO_VISTA_PREVIA_PX,
            false
        )
        if (vistaPrevia28 !== vistaPreviaNitida) {
            vistaPrevia28.recycle()
        }
        imagenVistaPrevia28.setImageBitmap(vistaPreviaNitida)
        mapaBitsVistaPreviaActual?.let { mapaAnterior ->
            if (mapaAnterior !== vistaPreviaNitida && !mapaAnterior.isRecycled) {
                mapaAnterior.recycle()
            }
        }
        mapaBitsVistaPreviaActual = vistaPreviaNitida

        val principales3 = resultado.probabilidadesPorDigito.take(3)
        filasTop3.forEachIndexed { indice, filaVista ->
            val elemento = principales3.getOrNull(indice)
            if (elemento != null) {
                filaVista.textoEtiqueta.text = getString(
                    R.string.formato_fila_top,
                    filaVista.rango,
                    elemento.digito
                )
                filaVista.barraProgreso.setProgressCompat(
                    (elemento.porcentajeConfianza * 10f).roundToInt(),
                    true
                )
                filaVista.textoPorcentaje.text = getString(
                    R.string.formato_porcentaje_digito,
                    elemento.porcentajeConfianza
                )
            } else {
                filaVista.textoEtiqueta.text = getString(R.string.formato_fila_vacia, filaVista.rango)
                filaVista.barraProgreso.setProgressCompat(0, false)
                filaVista.textoPorcentaje.setText(R.string.porcentaje_cero)
            }
        }
    }

    /**
     * Restablece los valores de predicción, limpia la miniatura y pone en 0% las barras Top 3.
     */
    private fun reiniciarResultados() {
        textoDigitoGanador.setText(R.string.guion_vacio)
        textoConfianzaGanadora.setText(R.string.etiqueta_confianza_inicial)
        textoTiempoInferencia.setText(R.string.etiqueta_tiempo_inicial)
        imagenVistaPrevia28.setImageDrawable(null)

        mapaBitsVistaPreviaActual?.let { mapaAnterior ->
            if (!mapaAnterior.isRecycled) {
                mapaAnterior.recycle()
            }
        }
        mapaBitsVistaPreviaActual = null

        filasTop3.forEach { filaVista ->
            filaVista.textoEtiqueta.text = getString(R.string.formato_fila_vacia, filaVista.rango)
            filaVista.barraProgreso.setProgressCompat(0, false)
            filaVista.textoPorcentaje.setText(R.string.porcentaje_cero)
        }
    }

    /**
     * Libera el mapa de bits de vista previa, detiene el ejecutor y cierra la sesión del modelo.
     */
    override fun onDestroy() {
        super.onDestroy()
        mapaBitsVistaPreviaActual?.let { mapaBits ->
            if (!mapaBits.isRecycled) {
                mapaBits.recycle()
            }
        }
        mapaBitsVistaPreviaActual = null
        ejecutorSegundoPlano.shutdownNow()
        clasificadorOnnx?.close()
        clasificadorOnnx = null
    }

    companion object {
        private const val ETIQUETA_LOG = "DetectIA"
        private const val NOMBRE_PREFERENCIAS = "preferencias_detectia"
        private const val CLAVE_MODO_OSCURO = "modo_oscuro"
        private const val TAMANO_VISTA_PREVIA_PX = 168
    }
}
