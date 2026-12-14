package unu.edu.detectia

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.content.res.Resources
import java.io.Closeable
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.exp

/**
 * Representa el porcentaje de confianza asignado por el clasificador a un dígito específico.
 */
data class ProbabilidadDigito(
    val digito: Int,
    val porcentajeConfianza: Float
)

/**
 * Encapsula la salida completa de la inferencia: dígito ganador, seguridad,
 * latencia en milisegundos y lista ordenada de probabilidades del 0 al 9.
 */
data class ResultadoPrediccion(
    val digitoGanador: Int,
    val confianzaGanadora: Float,
    val tiempoInferenciaMs: Double,
    val probabilidadesPorDigito: List<ProbabilidadDigito>
)

/**
 * Motor de inferencia local que ejecuta el modelo SVM mediante ONNX Runtime.
 * Mantiene una única sesión abierta durante el ciclo de vida de la pantalla.
 */
class ClasificadorOnnx private constructor(
    private val entornoOnnx: OrtEnvironment,
    private val sesionOnnx: OrtSession
) : Closeable {

    /**
     * Ejecuta la predicción sobre el vector normalizado de 784 características
     * y transforma los puntajes de salida en porcentajes de confianza ordenados.
     *
     * @param bufferPixeles Búfer flotante de capacidad 784 con valores en [0.0, 1.0].
     * @return Resultado con la clase ganadora, latencia y probabilidades por dígito.
     */
    fun predecirDigito(bufferPixeles: FloatBuffer): ResultadoPrediccion {
        require(bufferPixeles.capacity() == TOTAL_ENTRADAS) {
            "Se esperaban $TOTAL_ENTRADAS valores en el búfer, pero tiene ${bufferPixeles.capacity()}."
        }

        bufferPixeles.rewind()
        val inicioNanosegundos = System.nanoTime()

        var digitoGanador = 0
        var puntajesCrudos = FloatArray(TOTAL_CLASES)

        OnnxTensor.createTensor(
            entornoOnnx,
            bufferPixeles,
            longArrayOf(1L, TOTAL_ENTRADAS.toLong())
        ).use { tensorEntrada ->
            sesionOnnx.run(mapOf(NOMBRE_ENTRADA_ONNX to tensorEntrada)).use { resultadoOnnx ->
                digitoGanador = extraerDigitoGanador(resultadoOnnx[0].value)
                if (resultadoOnnx.size() > 1) {
                    puntajesCrudos = extraerPuntajesCrudos(resultadoOnnx[1].value)
                }
            }
        }

        val porcentajesConfianza = calcularPorcentajesSoftmax(puntajesCrudos)

        val probabilidadesPorDigito = (0 until TOTAL_CLASES).map { indiceDigito ->
            ProbabilidadDigito(
                digito = indiceDigito,
                porcentajeConfianza = porcentajesConfianza.getOrElse(indiceDigito) { 0f }
            )
        }.sortedByDescending { elemento -> elemento.porcentajeConfianza }

        val confianzaGanadora = porcentajesConfianza.getOrElse(digitoGanador) {
            probabilidadesPorDigito.firstOrNull()?.porcentajeConfianza ?: 0f
        }

        val tiempoInferenciaMs = (System.nanoTime() - inicioNanosegundos) / 1_000_000.0
        return ResultadoPrediccion(
            digitoGanador = digitoGanador,
            confianzaGanadora = confianzaGanadora,
            tiempoInferenciaMs = tiempoInferenciaMs,
            probabilidadesPorDigito = probabilidadesPorDigito
        )
    }

    /**
     * Convierte los puntajes de salida en porcentajes reales del 0% al 100%.
     * Si los datos ya suman aproximadamente 1.0 los escala a porcentaje; de lo contrario aplica Softmax.
     *
     * @param puntajesCrudos Arreglo con las 10 puntuaciones devueltas por el modelo.
     * @return Arreglo de 10 porcentajes de confianza entre 0 y 100.
     */
    fun calcularPorcentajesSoftmax(puntajesCrudos: FloatArray): FloatArray {
        if (puntajesCrudos.isEmpty()) {
            return FloatArray(TOTAL_CLASES)
        }

        val todosEntreCeroYUno = puntajesCrudos.all { valor -> valor in 0.0f..1.0f }
        val sumaCruda = puntajesCrudos.sum()
        if (todosEntreCeroYUno && abs(sumaCruda - 1.0f) <= 0.05f) {
            return FloatArray(puntajesCrudos.size) { indice ->
                puntajesCrudos[indice] * 100.0f
            }
        }

        var puntajeMaximo = Float.NEGATIVE_INFINITY
        for (valor in puntajesCrudos) {
            if (valor > puntajeMaximo) {
                puntajeMaximo = valor
            }
        }

        val exponenciales = DoubleArray(puntajesCrudos.size)
        var sumaExponenciales = 0.0
        for (indice in puntajesCrudos.indices) {
            val valorExp = exp((puntajesCrudos[indice] - puntajeMaximo).toDouble())
            exponenciales[indice] = valorExp
            sumaExponenciales += valorExp
        }

        if (sumaExponenciales <= 0.0) {
            return FloatArray(puntajesCrudos.size)
        }

        return FloatArray(puntajesCrudos.size) { indice ->
            ((exponenciales[indice] / sumaExponenciales) * 100.0).toFloat()
        }
    }

    /**
     * Extrae de forma segura la etiqueta entera predicha sin depender de un tipo único de arreglo.
     *
     * @param salidaCruda Objeto devuelto por el primer tensor de salida del modelo.
     * @return Dígito predicho como entero entre 0 y 9.
     */
    private fun extraerDigitoGanador(salidaCruda: Any?): Int {
        val digito = when (salidaCruda) {
            is LongArray -> salidaCruda.firstOrNull()?.toInt()
            is IntArray -> salidaCruda.firstOrNull()
            is FloatArray -> salidaCruda.firstOrNull()?.toInt()
            is DoubleArray -> salidaCruda.firstOrNull()?.toInt()
            is Array<*> -> when (val primerElemento = salidaCruda.firstOrNull()) {
                is LongArray -> primerElemento.firstOrNull()?.toInt()
                is IntArray -> primerElemento.firstOrNull()
                is FloatArray -> primerElemento.firstOrNull()?.toInt()
                is DoubleArray -> primerElemento.firstOrNull()?.toInt()
                is Number -> primerElemento.toInt()
                else -> null
            }
            is Number -> salidaCruda.toInt()
            else -> null
        }

        return digito ?: throw IllegalStateException(
            "Formato de etiqueta inesperado: ${salidaCruda?.javaClass?.name ?: "null"}"
        )
    }

    /**
     * Extrae de forma segura el vector de puntajes para las 10 clases desde el segundo tensor.
     *
     * @param salidaCruda Objeto devuelto por la segunda salida de la sesión ONNX.
     * @return Arreglo flotante con las puntuaciones de los dígitos del 0 al 9.
     */
    private fun extraerPuntajesCrudos(salidaCruda: Any?): FloatArray {
        val arreglo = when (salidaCruda) {
            is FloatArray -> salidaCruda
            is DoubleArray -> FloatArray(salidaCruda.size) { indice -> salidaCruda[indice].toFloat() }
            is Array<*> -> when (val primeraFila = salidaCruda.firstOrNull()) {
                is FloatArray -> primeraFila
                is DoubleArray -> FloatArray(primeraFila.size) { indice -> primeraFila[indice].toFloat() }
                else -> null
            }
            else -> null
        }

        return arreglo ?: FloatArray(TOTAL_CLASES)
    }

    /**
     * Libera los recursos nativos asociados a la sesión del modelo.
     */
    override fun close() {
        sesionOnnx.close()
    }

    companion object {
        private const val NOMBRE_ENTRADA_ONNX = "float_input"
        private const val TOTAL_ENTRADAS = 784
        private const val TOTAL_CLASES = 10
        private const val NOMBRE_ARCHIVO_CACHE = "modelo_digitos.onnx"

        /**
         * Inicializa el entorno y carga una sesión única desde el recurso empaquetado del modelo.
         *
         * @param contexto Contexto de aplicación utilizado para acceder a recursos y caché local.
         * @return Instancia lista de ClasificadorOnnx para ejecutar predicciones.
         */
        fun crearDesdeRecursos(contexto: Context): ClasificadorOnnx {
            val archivoModelo = prepararArchivoModelo(contexto)
            val entornoOnnx = OrtEnvironment.getEnvironment()
            val sesionOnnx = OrtSession.SessionOptions().use { opciones ->
                entornoOnnx.createSession(archivoModelo.absolutePath, opciones)
            }
            return ClasificadorOnnx(entornoOnnx, sesionOnnx)
        }

        /**
         * Copia el archivo del modelo desde `res/raw` hacia caché local si aún no existe o cambió.
         *
         * @param contexto Contexto de aplicación para leer recursos y escribir en `cacheDir`.
         * @return Archivo local listo para ser cargado por la sesión nativa.
         */
        private fun prepararArchivoModelo(contexto: Context): File {
            val archivoModelo = File(contexto.cacheDir, NOMBRE_ARCHIVO_CACHE)
            val tamanoRecurso = try {
                contexto.resources.openRawResourceFd(R.raw.modelo_digitos).use { descriptor ->
                    descriptor.length
                }
            } catch (_: Resources.NotFoundException) {
                -1L
            }

            if (archivoModelo.exists() && (
                    (tamanoRecurso > 0 && archivoModelo.length() == tamanoRecurso) ||
                    (tamanoRecurso <= 0 && archivoModelo.length() > 0)
                )
            ) {
                return archivoModelo
            }

            val archivoTemporal = File(contexto.cacheDir, "$NOMBRE_ARCHIVO_CACHE.tmp")
            contexto.resources.openRawResource(R.raw.modelo_digitos).use { entrada ->
                archivoTemporal.outputStream().use { salida ->
                    entrada.copyTo(salida)
                }
            }
            if (archivoModelo.exists()) {
                archivoModelo.delete()
            }
            if (!archivoTemporal.renameTo(archivoModelo)) {
                archivoTemporal.copyTo(archivoModelo, overwrite = true)
                archivoTemporal.delete()
            }
            return archivoModelo
        }
    }
}
