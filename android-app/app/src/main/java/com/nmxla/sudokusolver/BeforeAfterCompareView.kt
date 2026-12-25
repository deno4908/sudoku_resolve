package com.nmxla.sudokusolver

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.min

/**
 * Interactive Before / After Sudoku Comparison Slider View (matching the Web App's Compare mode).
 * Drag left/right anywhere on the image to reveal Original vs Solved Inverse-Perspective Overlay.
 */
class BeforeAfterCompareView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : View(context, attrs, defStyleAttr) {

    private var beforeBitmap: Bitmap? = null
    private var afterBitmap: Bitmap? = null
    private var splitFraction: Float = 0.35f
    private val destRect = RectF()
    private val density = context.resources.displayMetrics.density

    private val bmpPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        strokeWidth = 2.5f * density
        setShadowLayer(4f * density, 0f, 0f, Color.argb(130, 15, 23, 42))
    }
    private val handleBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#2563EB")
        style = Paint.Style.FILL
        setShadowLayer(6f * density, 0f, 2f * density, Color.argb(120, 15, 23, 42))
    }
    private val handleStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.STROKE
        strokeWidth = 2.2f * density
    }
    private val handleTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 13f * density
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
    }
    private val tagBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(190, 15, 23, 42)
    }
    private val tagTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 11f * density
        typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
    }

    init {
        setLayerType(LAYER_TYPE_SOFTWARE, null)
    }

    fun setImages(before: Bitmap?, after: Bitmap?) {
        beforeBitmap = before
        afterBitmap = after
        splitFraction = 0.35f
        invalidate()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (destRect.width() <= 1f) return super.onTouchEvent(event)
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_MOVE -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                splitFraction = ((event.x - destRect.left) / destRect.width()).coerceIn(0.04f, 0.96f)
                invalidate()
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val after = afterBitmap ?: beforeBitmap ?: return
        val before = beforeBitmap ?: after
        if (width <= 0 || height <= 0 || after.width <= 0 || after.height <= 0) return

        val pad = 4f * density
        val availW = (width - 2f * pad).coerceAtLeast(1f)
        val availH = (height - 2f * pad).coerceAtLeast(1f)
        val scale = min(availW / after.width.toFloat(), availH / after.height.toFloat())
        val drawW = after.width * scale
        val drawH = after.height * scale
        val left = (width - drawW) * 0.5f
        val top = (height - drawH) * 0.5f
        destRect.set(left, top, left + drawW, top + drawH)

        // Draw solved ("After") image across entire destination rect
        canvas.drawBitmap(after, null, destRect, bmpPaint)

        // Clip and draw original ("Before") image on the left portion
        val splitX = destRect.left + destRect.width() * splitFraction
        canvas.save()
        canvas.clipRect(destRect.left, destRect.top, splitX, destRect.bottom)
        canvas.drawBitmap(before, null, destRect, bmpPaint)
        canvas.restore()

        // Vertical divider line + tactile draggable cobalt circle handle
        canvas.drawLine(splitX, destRect.top, splitX, destRect.bottom, linePaint)
        val cy = destRect.centerY()
        val r = 16f * density
        canvas.drawCircle(splitX, cy, r, handleBgPaint)
        canvas.drawCircle(splitX, cy, r, handleStrokePaint)
        val fm = handleTextPaint.fontMetrics
        canvas.drawText("↔", splitX, cy - (fm.ascent + fm.descent) * 0.5f, handleTextPaint)

        // Subtle corner labels ("Ảnh gốc" / "Đáp án")
        drawTag(canvas, "Ảnh gốc", destRect.left + 8f * density, destRect.top + 8f * density, alignRight = false)
        drawTag(canvas, "Đáp án", destRect.right - 8f * density, destRect.top + 8f * density, alignRight = true)
    }

    private fun drawTag(canvas: Canvas, label: String, x: Float, y: Float, alignRight: Boolean) {
        val tw = tagTextPaint.measureText(label)
        val padH = 8f * density
        val padV = 4f * density
        val fm = tagTextPaint.fontMetrics
        val th = fm.descent - fm.ascent
        val boxW = tw + padH * 2f
        val boxH = th + padV * 2f
        val left = if (alignRight) x - boxW else x
        val rect = RectF(left, y, left + boxW, y + boxH)
        canvas.drawRoundRect(rect, 999f, 999f, tagBgPaint)
        canvas.drawText(label, left + padH, y + padV - fm.ascent, tagTextPaint)
    }
}
