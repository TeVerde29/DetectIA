package unu.edu.detectia

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import androidx.core.content.ContextCompat
import androidx.core.graphics.createBitmap
import kotlin.math.max
import kotlin.math.min

/**
 * Vista personalizada cuadrada para capturar trazos manuscritos del usuario.
 * Adapta sus colores de fondo y trazo según el tema activo (claro u oscuro)
 * manteniendo un pincel grueso de puntas redondeadas.
 */
class LienzoDibujo @JvmOverloads constructor(
    contexto: Context,
    atributos: AttributeSet? = null,
    estiloPorDefecto: Int = 0
) : View(contexto, atributos, estiloPorDefecto) {

    private val colorFondo: Int = ContextCompat.getColor(contexto, R.color.fondo_lienzo)
    private val colorTrazo: Int = ContextCompat.getColor(contexto, R.color.trazo_lienzo)

    private val pincelTrazo = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = colorTrazo
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        isDither = true
        strokeWidth = GROSOR_PINCEL_PX
    }

    private val trazoActual = Path()
    private var mapaBitsLienzo: Bitmap? = null
    private var lienzoInterno: Canvas? = null

    private var ultimaPosX = 0f
    private var ultimaPosY = 0f
    private var tieneTrazo = false

    var alCambiarEstadoDibujo: ((tieneContenido: Boolean) -> Unit)? = null

    /**
     * Ajusta las dimensiones medidas de la vista para conservar una proporción cuadrada.
     *
     * @param especificacionAncho Restricción de ancho entregada por el contenedor.
     * @param especificacionAlto Restricción de alto entregada por el contenedor.
     */
    override fun onMeasure(especificacionAncho: Int, especificacionAlto: Int) {
        super.onMeasure(especificacionAncho, especificacionAlto)
        val anchoMedido = measuredWidth
        val altoMedido = measuredHeight
        val ladoCuadrado = when {
            anchoMedido > 0 && altoMedido > 0 -> min(anchoMedido, altoMedido)
            anchoMedido > 0 -> anchoMedido
            else -> altoMedido
        }.coerceAtLeast(1)
        setMeasuredDimension(ladoCuadrado, ladoCuadrado)
    }

    /**
     * Inicializa o redimensiona el mapa de bits interno cuando cambia el tamaño de la vista.
     *
     * @param ancho Nuevo ancho en píxeles.
     * @param alto Nuevo alto en píxeles.
     * @param anchoAnterior Ancho previo antes del cambio.
     * @param altoAnterior Alto previo antes del cambio.
     */
    override fun onSizeChanged(
        ancho: Int,
        alto: Int,
        anchoAnterior: Int,
        altoAnterior: Int
    ) {
        super.onSizeChanged(ancho, alto, anchoAnterior, altoAnterior)
        if (ancho <= 0 || alto <= 0) return

        val mapaBitsPrevio = mapaBitsLienzo
        val nuevoMapaBits = createBitmap(ancho, alto)
        val nuevoLienzo = Canvas(nuevoMapaBits).apply {
            drawColor(colorFondo)
        }
        if (mapaBitsPrevio != null && tieneTrazo) {
            val rectanguloDestino = Rect(0, 0, ancho, alto)
            nuevoLienzo.drawBitmap(mapaBitsPrevio, null, rectanguloDestino, null)
        }
        mapaBitsPrevio?.recycle()
        mapaBitsLienzo = nuevoMapaBits
        lienzoInterno = nuevoLienzo
    }

    /**
     * Renderiza en pantalla el mapa de bits acumulado junto al trazo en curso.
     *
     * @param lienzo Superficie gráfica proporcionada por el sistema Android.
     */
    override fun onDraw(lienzo: Canvas) {
        super.onDraw(lienzo)
        val mapaActual = mapaBitsLienzo
        if (mapaActual != null) {
            lienzo.drawBitmap(mapaActual, 0f, 0f, null)
        } else {
            lienzo.drawColor(colorFondo)
        }
        lienzo.drawPath(trazoActual, pincelTrazo)
    }

    /**
     * Procesa los gestos táctiles del dedo para construir trazos suaves mediante curvas cuadráticas.
     *
     * @param evento Evento táctil con la acción y coordenadas del puntero.
     * @return Verdadero cuando la vista consume el evento táctil.
     */
    override fun onTouchEvent(evento: MotionEvent): Boolean {
        val posX = evento.x.coerceIn(0f, width.toFloat())
        val posY = evento.y.coerceIn(0f, height.toFloat())

        when (evento.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                trazoActual.reset()
                trazoActual.moveTo(posX, posY)
                trazoActual.lineTo(posX + 0.1f, posY + 0.1f)
                ultimaPosX = posX
                ultimaPosY = posY
                if (!tieneTrazo) {
                    tieneTrazo = true
                    alCambiarEstadoDibujo?.invoke(true)
                }
                invalidate()
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                val puntoMedioX = (ultimaPosX + posX) / 2f
                val puntoMedioY = (ultimaPosY + posY) / 2f
                trazoActual.quadTo(ultimaPosX, ultimaPosY, puntoMedioX, puntoMedioY)
                ultimaPosX = posX
                ultimaPosY = posY
                invalidate()
                return true
            }

            MotionEvent.ACTION_UP -> {
                trazoActual.lineTo(posX, posY)
                lienzoInterno?.drawPath(trazoActual, pincelTrazo)
                trazoActual.reset()
                parent?.requestDisallowInterceptTouchEvent(false)
                invalidate()
                performClick()
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                trazoActual.lineTo(posX, posY)
                lienzoInterno?.drawPath(trazoActual, pincelTrazo)
                trazoActual.reset()
                parent?.requestDisallowInterceptTouchEvent(false)
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(evento)
    }

    /**
     * Notifica al sistema de accesibilidad cuando finaliza una interacción táctil.
     *
     * @return Verdadero al completar el clic accesible.
     */
    override fun performClick(): Boolean {
        super.performClick()
        return true
    }

    /**
     * Borra todos los trazos actuales y restaura el color de fondo del lienzo.
     */
    fun limpiarLienzo() {
        trazoActual.reset()
        lienzoInterno?.drawColor(colorFondo)
        tieneTrazo = false
        alCambiarEstadoDibujo?.invoke(false)
        invalidate()
    }

    /**
     * Genera una copia inmutable del dibujo actual para enviarla al preprocesador.
     *
     * @return Mapa de bits ARGB_8888 con el contenido del lienzo.
     */
    fun capturarMapaBits(): Bitmap {
        val anchoSeguro = max(width, 1)
        val altoSeguro = max(height, 1)
        val mapaActual = mapaBitsLienzo
        if (mapaActual != null) {
            val copiaMapaBits = mapaActual.copy(Bitmap.Config.ARGB_8888, true)
            if (!trazoActual.isEmpty) {
                Canvas(copiaMapaBits).drawPath(trazoActual, pincelTrazo)
            }
            return copiaMapaBits
        }
        return createBitmap(anchoSeguro, altoSeguro).apply {
            Canvas(this).drawColor(colorFondo)
        }
    }

    /**
     * Indica si el usuario ha realizado algún trazo sobre el lienzo.
     *
     * @return Verdadero si existe contenido dibujado.
     */
    fun tieneDibujo(): Boolean = tieneTrazo

    companion object {
        private const val GROSOR_PINCEL_PX = 56f
    }
}
