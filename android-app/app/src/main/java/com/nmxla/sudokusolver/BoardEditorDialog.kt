package com.nmxla.sudokusolver

import android.app.AlertDialog
import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.text.InputType
import android.view.Gravity
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.GridLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.util.Locale

/**
 * Editorial Paper-Ink N x N Sudoku Matrix Editor Dialog.
 */
object BoardEditorDialog {

    fun show(
        context: Context,
        initialBoard: Array<IntArray>,
        confidences: Array<FloatArray>? = null,
        conflicts: List<Pair<Int, Int>> = emptyList(),
        asSystemOverlay: Boolean = false,
        titleText: String? = null,
        positiveLabel: String = "Giải lại",
        onReSolve: (Array<IntArray>) -> Unit,
    ) {
        val n = initialBoard.size
        val board = Array(n) { r -> initialBoard[r].clone() }
        val conflictSet = conflicts.toSet()
        var selR = 0
        var selC = 0
        val cellViews = Array(n) { arrayOfNulls<TextView>(n) }
        val density = context.resources.displayMetrics.density

        val root = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding((18 * density).toInt(), (18 * density).toInt(), (18 * density).toInt(), (14 * density).toInt())
            background = GradientDrawable().apply {
                setColor(Color.parseColor("#FFFFFF"))
                cornerRadius = 14 * density
                setStroke((1 * density).toInt(), Color.parseColor("#E5E2DA"))
            }
        }

        val title = TextView(context).apply {
            text = titleText ?: "Sửa bảng Sudoku ${n}×${n}"
            setTextColor(Color.parseColor("#0F172A"))
            textSize = 16.5f
            setTypeface(null, Typeface.BOLD)
        }
        val subtitle = TextView(context).apply {
            setTextColor(Color.parseColor("#52525B"))
            textSize = 12f
            setPadding(0, (3 * density).toInt(), 0, (10 * density).toInt())
        }
        root.addView(title)
        root.addView(subtitle)

        fun updateSubtitle() {
            val v = board[selR][selC]
            val conf = confidences?.getOrNull(selR)?.getOrNull(selC) ?: 1f
            val confText = if (v > 0) {
                String.format(Locale.US, "Tin cậy OCR: %.1f%%", (conf * 100f).coerceAtMost(99.9f))
            } else {
                "Ô trống"
            }
            subtitle.text = "Ô (${selR + 1}, ${selC + 1}) · $confText"
        }

        fun refreshAllStyles() {
            updateSubtitle()
            for (r in 0 until n) {
                for (c in 0 until n) {
                    val tv = cellViews[r][c] ?: continue
                    val v = board[r][c]
                    tv.text = if (v > 0) v.toString() else ""
                    val isSel = (r == selR && c == selC)
                    val isPeer = !isSel && (r == selR || c == selC)
                    val isConflict = conflictSet.contains(Pair(r, c))
                    val isLowConf = v > 0 && (confidences?.getOrNull(r)?.getOrNull(c) ?: 1f) < 0.85f

                    tv.background = GradientDrawable().apply {
                        cornerRadius = 4 * density
                        setColor(
                            when {
                                isSel -> Color.parseColor("#BFDBFE")
                                isConflict -> Color.parseColor("#FFF1F2")
                                isLowConf -> Color.parseColor("#FFFBEB")
                                isPeer -> Color.parseColor("#F1F5F9")
                                v > 0 -> Color.parseColor("#F6F5F0")
                                else -> Color.parseColor("#FFFFFF")
                            }
                        )
                        setStroke(
                            if (isSel) (2 * density).toInt() else (1 * density).toInt(),
                            when {
                                isSel -> Color.parseColor("#1D4ED8")
                                isConflict -> Color.parseColor("#BE123C")
                                isLowConf -> Color.parseColor("#B45309")
                                else -> Color.parseColor("#E4E1D8")
                            },
                        )
                    }
                    tv.setTextColor(
                        when {
                            isConflict -> Color.parseColor("#BE123C")
                            v > 0 -> Color.parseColor("#18181B")
                            else -> Color.parseColor("#71717A")
                        }
                    )
                }
            }
        }

        val grid = GridLayout(context).apply {
            rowCount = n
            columnCount = n
            alignmentMode = GridLayout.ALIGN_BOUNDS
        }

        val cellDp = (306f / n.coerceAtLeast(3)).coerceIn(26f, 50f)
        val cellPx = (cellDp * density).toInt()
        val gapThin = (1 * density).toInt()
        val gapThick = (4 * density).toInt()
        val boxR = (kotlin.math.sqrt(n.toDouble()).toInt() downTo 1).first { n % it == 0 }
        val boxC = n / boxR

        for (r in 0 until n) {
            for (c in 0 until n) {
                val tv = TextView(context).apply {
                    gravity = Gravity.CENTER
                    textSize = if (n <= 9) 15f else 11.5f
                    typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                    setOnClickListener {
                        selR = r
                        selC = c
                        refreshAllStyles()
                    }
                }
                val lp = GridLayout.LayoutParams(
                    GridLayout.spec(r),
                    GridLayout.spec(c),
                ).apply {
                    width = cellPx
                    height = cellPx
                    setMargins(
                        if (boxC > 1 && c > 0 && c % boxC == 0) gapThick else gapThin,
                        if (boxR > 1 && r > 0 && r % boxR == 0) gapThick else gapThin,
                        gapThin,
                        gapThin,
                    )
                }
                cellViews[r][c] = tv
                grid.addView(tv, lp)
            }
        }
        refreshAllStyles()

        val hScroll = HorizontalScrollView(context).apply { addView(grid) }
        val vScroll = ScrollView(context).apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                if (n > 12) (280 * density).toInt() else LinearLayout.LayoutParams.WRAP_CONTENT,
            )
            addView(hScroll)
        }
        root.addView(vScroll)

        if (n > 9) {
            val row = LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                setPadding(0, (10 * density).toInt(), 0, 0)
            }
            val etNum = EditText(context).apply {
                hint = "Số 0..$n"
                inputType = InputType.TYPE_CLASS_NUMBER
                setTextColor(Color.parseColor("#18181B"))
                setHintTextColor(Color.parseColor("#71717A"))
                setBackgroundColor(Color.parseColor("#F2F0EA"))
                setPadding((10 * density).toInt(), (8 * density).toInt(), (10 * density).toInt(), (8 * density).toInt())
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            }
            val btnSet = Button(context).apply {
                text = "Gán"
                setTextColor(Color.WHITE)
                background = GradientDrawable().apply {
                    setColor(Color.parseColor("#18181B"))
                    cornerRadius = 8 * density
                }
                setOnClickListener {
                    val v = etNum.text.toString().toIntOrNull()
                    if (v != null && v in 0..n) {
                        board[selR][selC] = v
                        refreshAllStyles()
                    }
                }
            }
            row.addView(etNum)
            row.addView(btnSet)
            root.addView(row)
        }

        val numButtons = n.coerceAtMost(9)
        val totalBtns = numButtons + 1
        val cols = 5
        val keypad = GridLayout(context).apply {
            rowCount = (totalBtns + cols - 1) / cols
            columnCount = cols
            setPadding(0, (12 * density).toInt(), 0, 0)
        }
        val labels = (1..numButtons).map { it.toString() } + listOf("Xóa")
        labels.forEachIndexed { idx, lbl ->
            val isClear = idx == numButtons
            val btn = TextView(context).apply {
                text = lbl
                gravity = Gravity.CENTER
                textSize = if (isClear) 12f else 15f
                typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                setTextColor(if (isClear) Color.parseColor("#BE123C") else Color.parseColor("#18181B"))
                background = GradientDrawable().apply {
                    cornerRadius = 8 * density
                    setColor(if (isClear) Color.parseColor("#FFF1F2") else Color.parseColor("#F7F6F2"))
                    setStroke((1 * density).toInt(), if (isClear) Color.parseColor("#FECDD3") else Color.parseColor("#CFCAC0"))
                }
                setOnClickListener {
                    board[selR][selC] = if (isClear) 0 else (idx + 1)
                    refreshAllStyles()
                }
            }
            val lp = GridLayout.LayoutParams(
                GridLayout.spec(idx / cols),
                GridLayout.spec(idx % cols),
            ).apply {
                width = (56 * density).toInt()
                height = (42 * density).toInt()
                setMargins((3 * density).toInt(), (3 * density).toInt(), (3 * density).toInt(), (3 * density).toInt())
            }
            keypad.addView(btn, lp)
        }
        root.addView(keypad)

        val dialog = AlertDialog.Builder(context)
            .setView(root)
            .setPositiveButton(positiveLabel) { _, _ -> onReSolve(board) }
            .setNeutralButton("Xóa hết", null)
            .setNegativeButton("Đóng", null)
            .create()

        if (asSystemOverlay) {
            val type = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
            } else {
                @Suppress("DEPRECATION")
                WindowManager.LayoutParams.TYPE_PHONE
            }
            dialog.window?.setType(type)
        }
        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_NEUTRAL)?.setOnClickListener {
            for (r in 0 until n) for (c in 0 until n) board[r][c] = 0
            refreshAllStyles()
        }
    }
}
