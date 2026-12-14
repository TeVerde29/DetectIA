package unu.edu.detectia

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import androidx.core.graphics.createBitmap
import androidx.core.graphics.get
import androidx.core.graphics.scale
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Representa el resultado obtenido tras transformar el dibujo del lienzo en una entrada válida.
 */
sealed class ResultadoPreprocesamiento {
    data class Exito(
        val bufferPixeles: FloatBuffer,
        val mapaBitsVistaPrevia: Bitmap
    ) : ResultadoPreprocesamiento()

    data object LienzoVacio : ResultadoPreprocesamiento()
}

/**
 * Preprocesador encargado de replicar el estándar MNIST sobre la imagen dibujada.
 * Recorta el dígito, lo escala a 20 píxeles, lo centra en 28x28 y normaliza la tinta
 * garantizando fondo 0.0 y trazo 1.0 sin importar si la interfaz está en modo claro u oscuro.
 */
object PreprocesadorDigito {

    const val TAMANO_ENTRADA_PX = 28
    const val TOTAL_CARACTERISTICAS = TAMANO_ENTRADA_PX * TAMANO_ENTRADA_PX
    private const val TAMANO_CAJA_MNIST_PX = 20
    private const val UMBRAL_TINTA = 15

    /**
     * Convierte el mapa de bits capturado en un vector normalizado de 784 flotantes
     * y en una miniatura centrada de 28x28 píxeles para mostrar en pantalla.
     *
     * @param mapaBitsOriginal Imagen capturada directamente desde el lienzo táctil.
     * @param fondoClaro Indica si el lienzo tiene fondo blanco (true) para invertir la intensidad.
     * @return Resultado exitoso con el FloatBuffer y vista previa, o LienzoVacio si no hay trazos.
     */
    fun procesarMapaBits(
        mapaBitsOriginal: Bitmap,
        fondoClaro: Boolean
    ): ResultadoPreprocesamiento {
        val anchoOriginal = mapaBitsOriginal.width
        val altoOriginal = mapaBitsOriginal.height
        if (anchoOriginal <= 0 || altoOriginal <= 0) {
            return ResultadoPreprocesamiento.LienzoVacio
        }

        val pixelesOriginales = IntArray(anchoOriginal * altoOriginal)
        mapaBitsOriginal.getPixels(pixelesOriginales, 0, anchoOriginal, 0, 0, anchoOriginal, altoOriginal)

        var minX = anchoOriginal
        var minY = altoOriginal
        var maxX = -1
        var maxY = -1

        for (filaY in 0 until altoOriginal) {
            val desplazamientoFila = filaY * anchoOriginal
            for (columnaX in 0 until anchoOriginal) {
                val intensidadTinta = calcularIntensidadTinta(
                    pixelesOriginales[desplazamientoFila + columnaX],
                    fondoClaro
                )
                if (intensidadTinta > UMBRAL_TINTA) {
                    if (columnaX < minX) minX = columnaX
                    if (columnaX > maxX) maxX = columnaX
                    if (filaY < minY) minY = filaY
                    if (filaY > maxY) maxY = filaY
                }
            }
        }

        if (maxX < minX || maxY < minY) {
            return ResultadoPreprocesamiento.LienzoVacio
        }

        val anchoRecorte = maxX - minX + 1
        val altoRecorte = maxY - minY + 1

        val bitmapRecortado = Bitmap.createBitmap(
            mapaBitsOriginal,
            minX,
            minY,
            anchoRecorte,
            altoRecorte
        )

        val anchoEscalado: Int
        val altoEscalado: Int
        if (anchoRecorte >= altoRecorte) {
            anchoEscalado = TAMANO_CAJA_MNIST_PX
            altoEscalado = max(
                1,
                (TAMANO_CAJA_MNIST_PX.toFloat() * altoRecorte / anchoRecorte).roundToInt()
            )
        } else {
            altoEscalado = TAMANO_CAJA_MNIST_PX
            anchoEscalado = max(
                1,
                (TAMANO_CAJA_MNIST_PX.toFloat() * anchoRecorte / altoRecorte).roundToInt()
            )
        }

        val bitmapEscalado20 = bitmapRecortado.scale(anchoEscalado, altoEscalado, true)
        if (bitmapRecortado !== mapaBitsOriginal && bitmapRecortado !== bitmapEscalado20) {
            bitmapRecortado.recycle()
        }

        var sumaMasa = 0.0
        var sumaPonderadaX = 0.0
        var sumaPonderadaY = 0.0

        for (filaY in 0 until altoEscalado) {
            for (columnaX in 0 until anchoEscalado) {
                val intensidadTinta = calcularIntensidadTinta(
                    bitmapEscalado20[columnaX, filaY],
                    fondoClaro
                ).toDouble()
                if (intensidadTinta > 0.0) {
                    sumaMasa += intensidadTinta
                    sumaPonderadaX += columnaX * intensidadTinta
                    sumaPonderadaY += filaY * intensidadTinta
                }
            }
        }

        if (sumaMasa <= 0.0) {
            bitmapEscalado20.recycle()
            return ResultadoPreprocesamiento.LienzoVacio
        }

        val centroMasaX = sumaPonderadaX / sumaMasa
        val centroMasaY = sumaPonderadaY / sumaMasa
        val centroLienzo = (TAMANO_ENTRADA_PX - 1) / 2.0

        val desplazamientoX = (centroLienzo - centroMasaX)
            .roundToInt()
            .coerceIn(0, TAMANO_ENTRADA_PX - anchoEscalado)
        val desplazamientoY = (centroLienzo - centroMasaY)
            .roundToInt()
            .coerceIn(0, TAMANO_ENTRADA_PX - altoEscalado)

        val bitmapCentrado28 = createBitmap(TAMANO_ENTRADA_PX, TAMANO_ENTRADA_PX)
        val lienzoCentrado = Canvas(bitmapCentrado28)
        lienzoCentrado.drawColor(if (fondoClaro) Color.WHITE else Color.BLACK)
        val pincelSuavizado = Paint(Paint.FILTER_BITMAP_FLAG)
        lienzoCentrado.drawBitmap(
            bitmapEscalado20,
            desplazamientoX.toFloat(),
            desplazamientoY.toFloat(),
            pincelSuavizado
        )
        bitmapEscalado20.recycle()

        // Siempre envía al modelo fondo negro (0.0) y trazo blanco (1.0)
        val bufferPixeles = FloatBuffer.allocate(TOTAL_CARACTERISTICAS)
        for (filaY in 0 until TAMANO_ENTRADA_PX) {
            for (columnaX in 0 until TAMANO_ENTRADA_PX) {
                val intensidadNormalizada = calcularIntensidadTinta(
                    bitmapCentrado28[columnaX, filaY],
                    fondoClaro
                )
                bufferPixeles.put(intensidadNormalizada / 255.0f)
            }
        }

        bufferPixeles.rewind()
        return ResultadoPreprocesamiento.Exito(
            bufferPixeles = bufferPixeles,
            mapaBitsVistaPrevia = bitmapCentrado28
        )
    }

    /**
     * Obtiene la intensidad de tinta entre 0 y 255 a partir del color del píxel.
     * Invierte el canal rojo cuando el lienzo utiliza fondo blanco y trazo negro.
     *
     * @param pixelArgb Color del píxel en formato ARGB.
     * @param fondoClaro Verdadero si el fondo del lienzo es blanco.
     * @return Intensidad de tinta en el rango [0, 255].
     */
    private fun calcularIntensidadTinta(pixelArgb: Int, fondoClaro: Boolean): Int {
        val canalRojo = Color.red(pixelArgb)
        return if (fondoClaro) 255 - canalRojo else canalRojo
    }
}
