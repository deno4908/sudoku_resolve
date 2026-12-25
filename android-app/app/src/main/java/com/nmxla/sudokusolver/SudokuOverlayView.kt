package com.nmxla.sudokusolver

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Full-screen / CameraX transparent AR overlay view.
 * Draws crisp corner markers around the detected quadrilateral and projects newly solved
 * Sudoku digits via exact perspective homography in calm cobalt (light) or sky-blue (dark).
 */
class SudokuOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : View(context, attrs, defStyleAttr) {

    private var detectedBoard: Array<IntArray>? = null
    private var solvedBoard: Array<IntArray>? = null
    private var quadNorm: List<Pair<Float, Float>>? = null
    private var darkMode: Boolean = false
    private var sourceWidth: Int = 0
    private var sourceHeight: Int = 0
    private var fillCenterMapping: Boolean = false
    private var screenSpaceW: Int = 0
    private var screenSpaceH: Int = 0
    private val locOnScreen = IntArray(2)

    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.5f
        color = Color.argb(145, 29, 78, 216)
    }

    private val scanningBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.2f
        color = Color.argb(180, 255, 255, 255)
    }

    private val bracketPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 6.5f
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        color = Color.argb(235, 37, 99, 235)
    }

    private val strokeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }

    private val fillTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }

    /** Configures PreviewView FILL_CENTER (object-fit: cover) coordinate mapping for live camera AR. */
    fun setSourceFrameSize(frameWidth: Int, frameHeight: Int, fillCenter: Boolean = true) {
        sourceWidth = frameWidth
        sourceHeight = frameHeight
        fillCenterMapping = fillCenter
        screenSpaceW = 0
        screenSpaceH = 0
    }

    /** Configures exact full-display MediaProjection coordinate mapping (auto-compensates status bar / notch / nav insets!). */
    fun setAbsoluteScreenSpace(fullScreenW: Int, fullScreenH: Int) {
        screenSpaceW = fullScreenW
        screenSpaceH = fullScreenH
        fillCenterMapping = false
    }

    fun updateSolution(
        detected: Array<IntArray>?,
        solved: Array<IntArray>?,
        quadNormalized: List<Pair<Float, Float>>?,
        darkModeBoard: Boolean = false,
    ) {
        detectedBoard = detected
        solvedBoard = solved
        quadNorm = quadNormalized
        darkMode = darkModeBoard
        invalidate()
    }

    fun updateScanningQuad(quadNormalized: List<Pair<Float, Float>>?, darkModeBoard: Boolean = false) {
        detectedBoard = null
        solvedBoard = null
        quadNorm = quadNormalized
        darkMode = darkModeBoard
        invalidate()
    }

    fun clear() {
        detectedBoard = null
        solvedBoard = null
        quadNorm = null
        invalidate()
    }

    private fun mapNormPoint(nx: Float, ny: Float, vw: Float, vh: Float): Pair<Float, Float> {
        if (screenSpaceW > 0 && screenSpaceH > 0) {
            return Pair(nx * screenSpaceW - locOnScreen[0], ny * screenSpaceH - locOnScreen[1])
        }
        if (!fillCenterMapping || sourceWidth <= 0 || sourceHeight <= 0) {
            return Pair(nx * vw, ny * vh)
        }
        val sw = sourceWidth.toFloat()
        val sh = sourceHeight.toFloat()
        val scale = max(vw / sw, vh / sh)
        val drawnW = sw * scale
        val drawnH = sh * scale
        val offsetX = (vw - drawnW) * 0.5f
        val offsetY = (vh - drawnH) * 0.5f
        return Pair(offsetX + nx * drawnW, offsetY + ny * drawnH)
    }

    private fun drawCornerBracket(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        ax: Float,
        ay: Float,
        bx: Float,
        by: Float,
        frac: Float = 0.09f,
    ) {
        val p = Path().apply {
            moveTo(cx + (ax - cx) * frac, cy + (ay - cy) * frac)
            lineTo(cx, cy)
            lineTo(cx + (bx - cx) * frac, cy + (by - cy) * frac)
        }
        canvas.drawPath(p, bracketPaint)
    }

    private class UnitHomography(
        val a: Float, val b: Float, val c: Float,
        val d: Float, val e: Float, val f: Float,
        val g: Float, val h: Float,
        val fallback: Boolean,
        val x0: Float, val y0: Float,
        val x1: Float, val y1: Float,
        val x2: Float, val y2: Float,
        val x3: Float, val y3: Float,
    ) {
        fun project(u: Float, v: Float): Pair<Float, Float> {
            if (fallback) {
                val x = (1 - u) * (1 - v) * x0 + u * (1 - v) * x1 + u * v * x2 + (1 - u) * v * x3
                val y = (1 - u) * (1 - v) * y0 + u * (1 - v) * y1 + u * v * y2 + (1 - u) * v * y3
                return Pair(x, y)
            }
            val denom = g * u + h * v + 1f
            return Pair((a * u + b * v + c) / denom, (d * u + e * v + f) / denom)
        }
    }

    private fun buildHomography(
        x0: Float, y0: Float,
        x1: Float, y1: Float,
        x2: Float, y2: Float,
        x3: Float, y3: Float,
    ): UnitHomography {
        val dx1 = x1 - x2
        val dx2 = x3 - x2
        val dx3 = x0 - x1 + x2 - x3
        val dy1 = y1 - y2
        val dy2 = y3 - y2
        val dy3 = y0 - y1 + y2 - y3
        val det = dx1 * dy2 - dx2 * dy1
        if (abs(det) < 1e-4f) {
            return UnitHomography(0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, true, x0, y0, x1, y1, x2, y2, x3, y3)
        }
        val g = (dx3 * dy2 - dx2 * dy3) / det
        val h = (dx1 * dy3 - dx3 * dy1) / det
        return UnitHomography(
            a = x1 - x0 + g * x1,
            b = x3 - x0 + h * x3,
            c = x0,
            d = y1 - y0 + g * y1,
            e = y3 - y0 + h * y3,
            f = y0,
            g = g,
            h = h,
            fallback = false,
            x0 = x0, y0 = y0, x1 = x1, y1 = y1, x2 = x2, y2 = y2, x3 = x3, y3 = y3,
        )
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val q = quadNorm ?: return
        if (q.size != 4 || width <= 0 || height <= 0) return

        val w = width.toFloat()
        val h = height.toFloat()
        if (screenSpaceW > 0 && screenSpaceH > 0) {
            getLocationOnScreen(locOnScreen)
        }

        val (tlX, tlY) = mapNormPoint(q[0].first, q[0].second, w, h)
        val (trX, trY) = mapNormPoint(q[1].first, q[1].second, w, h)
        val (brX, brY) = mapNormPoint(q[2].first, q[2].second, w, h)
        val (blX, blY) = mapNormPoint(q[3].first, q[3].second, w, h)

        val det = detectedBoard
        val sol = solvedBoard
        val hasSolution = det != null && sol != null

        val frame = Path().apply {
            moveTo(tlX, tlY)
            lineTo(trX, trY)
            lineTo(brX, brY)
            lineTo(blX, blY)
            close()
        }
        bracketPaint.color = when {
            !hasSolution -> Color.argb(235, 255, 255, 255)
            darkMode -> Color.argb(240, 147, 197, 253)
            else -> Color.argb(235, 29, 78, 216)
        }
        canvas.drawPath(frame, if (hasSolution) borderPaint else scanningBorderPaint)
        drawCornerBracket(canvas, tlX, tlY, trX, trY, blX, blY)
        drawCornerBracket(canvas, trX, trY, tlX, tlY, brX, brY)
        drawCornerBracket(canvas, brX, brY, trX, trY, blX, blY)
        drawCornerBracket(canvas, blX, blY, tlX, tlY, brX, brY)

        if (!hasSolution) return
        val n = sol!!.size
        if (n < 2) return

        if (darkMode) {
            fillTextPaint.color = Color.argb(248, 147, 197, 253)
            strokeTextPaint.color = Color.argb(230, 15, 23, 42)
        } else {
            fillTextPaint.color = Color.argb(248, 29, 78, 216)
            strokeTextPaint.color = Color.argb(242, 255, 255, 255)
        }

        val homography = buildHomography(tlX, tlY, trX, trY, brX, brY, blX, blY)
        for (r in 0 until n) {
            val vCenter = (r + 0.5f) / n.toFloat()
            val vTop = r.toFloat() / n.toFloat()
            val vBot = (r + 1).toFloat() / n.toFloat()
            for (c in 0 until n) {
                if (det!![r][c] != 0) continue
                val digit = sol[r][c]
                if (digit !in 1..n) continue

                val uCenter = (c + 0.5f) / n.toFloat()
                val (cx, cy) = homography.project(uCenter, vCenter)
                val (lx, ly) = homography.project(c.toFloat() / n.toFloat(), vCenter)
                val (rx, ry) = homography.project((c + 1).toFloat() / n.toFloat(), vCenter)
                val (tx, ty) = homography.project(uCenter, vTop)
                val (bx, by) = homography.project(uCenter, vBot)
                val cellPx = min(hypot(rx - lx, ry - ly), hypot(bx - tx, by - ty))

                val label = digit.toString()
                val scaleFactor = when (label.length) {
                    1 -> 0.64f
                    2 -> 0.46f
                    else -> 0.35f
                }
                val textSize = (cellPx * scaleFactor).coerceIn(10f, 110f)
                fillTextPaint.textSize = textSize
                strokeTextPaint.textSize = textSize
                strokeTextPaint.strokeWidth = (textSize * 0.16f).coerceIn(2.2f, 8.5f)

                val fm = fillTextPaint.fontMetrics
                val baselineOffset = -(fm.ascent + fm.descent) / 2f

                canvas.drawText(label, cx, cy + baselineOffset, strokeTextPaint)
                canvas.drawText(label, cx, cy + baselineOffset, fillTextPaint)
            }
        }
    }
}
