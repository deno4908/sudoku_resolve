package com.nmxla.sudokusolver

import android.animation.ValueAnimator
import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.view.animation.DecelerateInterpolator
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.io.ByteArrayOutputStream
import kotlin.math.abs

class FloatingScannerService : Service() {

    companion object {
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_RESULT_DATA = "result_data"
        const val EXTRA_SERVER_URL = "server_url"
        const val EXTRA_MODEL = "model"
        const val EXTRA_GRID_SIZE = "grid_size"
        const val EXTRA_OFFLINE_MODE = "offline_mode"
        private const val CHANNEL_ID = "sudoku_floating_scanner"
        private const val NOTIF_ID = 1001
    }

    private lateinit var windowManager: WindowManager
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val mainHandler = Handler(Looper.getMainLooper())

    private var serverUrl: String = "http://192.168.1.10:8000"
    private var modelName: String = "cnn"
    private var offlineMode: Boolean = true
    private var forcedGridSize: Int? = null
    private var bubbleLabel: String = "9×9"

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var screenW: Int = 1080
    private var screenH: Int = 2400
    private var screenDpi: Int = 420

    private var overlayView: SudokuOverlayView? = null
    private var bubbleView: TextView? = null
    private var controlBar: LinearLayout? = null
    private var isScanning: Boolean = false
    private var overlayVisible: Boolean = true
    private var lastResponse: SolveResponse? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        windowManager = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        initScreenMetrics()
        startForegroundNotification()
        // Pre-warm OpenCV + v8 Fast ONNX in background so first floating tap is instant!
        serviceScope.launch(Dispatchers.Default) {
            runCatching { OfflineSudokuEngine.ensureInitialized(applicationContext) }
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent == null) {
            stopSelf()
            return START_NOT_STICKY
        }

        serverUrl = intent.getStringExtra(EXTRA_SERVER_URL) ?: serverUrl
        modelName = intent.getStringExtra(EXTRA_MODEL) ?: modelName
        offlineMode = intent.getBooleanExtra(EXTRA_OFFLINE_MODE, true)
        val reqN = intent.getIntExtra(EXTRA_GRID_SIZE, -1)
        forcedGridSize = if (reqN in 2..100) reqN else null
        bubbleLabel = forcedGridSize?.let { "${it}×${it}" } ?: "9×9"

        val resultCode = intent.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED)
        val resultData: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent.getParcelableExtra(EXTRA_RESULT_DATA)
        }

        if (resultCode != Activity.RESULT_OK || resultData == null) {
            Toast.makeText(this, "Không có quyền chụp màn hình MediaProjection.", Toast.LENGTH_SHORT).show()
            stopSelf()
            return START_NOT_STICKY
        }

        setupMediaProjection(resultCode, resultData)
        setupOverlayViews()
        val modeTag = if (offlineMode) "Offline v8 (trên máy)" else "Server PC ($serverUrl)"
        Toast.makeText(this, "Nút nổi đã bật [$modeTag]. Mở game Sudoku và chạm nút nổi để quét.", Toast.LENGTH_LONG).show()
        return START_NOT_STICKY
    }

    private fun initScreenMetrics() {
        val dm = DisplayMetrics()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            // maximumWindowMetrics ALWAYS equals the exact physical display captured by MediaProjection!
            val bounds = windowManager.maximumWindowMetrics.bounds
            screenW = bounds.width()
            screenH = bounds.height()
            screenDpi = resources.displayMetrics.densityDpi
        } else {
            @Suppress("DEPRECATION")
            windowManager.defaultDisplay.getRealMetrics(dm)
            screenW = dm.widthPixels
            screenH = dm.heightPixels
            screenDpi = dm.densityDpi
        }
    }

    private fun startForegroundNotification() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                CHANNEL_ID,
                "Sudoku Floating Scanner",
                NotificationManager.IMPORTANCE_LOW,
            )
            val nm = getSystemService(NotificationManager::class.java)
            nm.createNotificationChannel(ch)
        }
        val notif = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(this)
        }
            .setContentTitle("Sudoku Solver v8 đang chạy nổi")
            .setContentText("Chạm nút nổi để quét & giải màn hình game Sudoku")
            .setSmallIcon(R.drawable.ic_notif_sudoku)
            .build()

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
        } else {
            startForeground(NOTIF_ID, notif)
        }
    }

    private fun setupMediaProjection(resultCode: Int, data: Intent) {
        releaseProjection()
        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val mp = mpm.getMediaProjection(resultCode, data) ?: run {
            stopSelf()
            return
        }
        mediaProjection = mp

        mp.registerCallback(
            object : MediaProjection.Callback() {
                override fun onStop() {
                    mainHandler.post { stopSelf() }
                }
            },
            mainHandler,
        )

        imageReader = ImageReader.newInstance(screenW, screenH, PixelFormat.RGBA_8888, 2)
        virtualDisplay = mp.createVirtualDisplay(
            "SudokuScreenCapture",
            screenW,
            screenH,
            screenDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader!!.surface,
            null,
            mainHandler,
        )
    }

    private fun overlayWindowType(): Int =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }

    private fun setupOverlayViews() {
        removeOverlayViews()
        val density = resources.displayMetrics.density

        val arView = SudokuOverlayView(this).apply {
            visibility = View.GONE
            setAbsoluteScreenSpace(screenW, screenH)
        }
        val arParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT,
        ).apply {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
                fitInsetsTypes = 0
            } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
        }
        windowManager.addView(arView, arParams)
        overlayView = arView

        // Sleek floating cobalt-glass bubble with smooth edge-snap
        val bubbleSize = (56 * density).toInt()
        val edgeMargin = (12 * density).toInt()
        val bubble = TextView(this).apply {
            text = bubbleLabel
            gravity = Gravity.CENTER
            textSize = 13.5f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            setTextColor(Color.WHITE)
            setBackgroundResource(R.drawable.bg_bubble)
            elevation = 14f
        }
        val bubbleParams = WindowManager.LayoutParams(
            bubbleSize,
            bubbleSize,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = screenW - bubbleSize - edgeMargin
            y = (screenH * 0.34f).toInt()
        }

        var initX = 0
        var initY = 0
        var touchX = 0f
        var touchY = 0f
        val tapSlop = 12 * density

        bubble.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    initX = bubbleParams.x
                    initY = bubbleParams.y
                    touchX = event.rawX
                    touchY = event.rawY
                    bubble.animate().scaleX(0.92f).scaleY(0.92f).setDuration(80).start()
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    bubbleParams.x = (initX + (event.rawX - touchX).toInt()).coerceIn(0, screenW - bubbleSize)
                    bubbleParams.y = (initY + (event.rawY - touchY).toInt()).coerceIn(edgeMargin, screenH - bubbleSize - edgeMargin)
                    windowManager.updateViewLayout(bubble, bubbleParams)
                    true
                }
                MotionEvent.ACTION_UP -> {
                    bubble.animate().scaleX(1f).scaleY(1f).setDuration(100).start()
                    val dx = abs(event.rawX - touchX)
                    val dy = abs(event.rawY - touchY)
                    if (dx < tapSlop && dy < tapSlop) {
                        triggerScreenScan()
                    } else {
                        val targetX = if (bubbleParams.x + bubbleSize / 2 < screenW / 2) {
                            edgeMargin
                        } else {
                            screenW - bubbleSize - edgeMargin
                        }
                        ValueAnimator.ofInt(bubbleParams.x, targetX).apply {
                            duration = 200
                            interpolator = DecelerateInterpolator()
                            addUpdateListener { anim ->
                                bubbleParams.x = anim.animatedValue as Int
                                try {
                                    windowManager.updateViewLayout(bubble, bubbleParams)
                                } catch (_: Exception) {
                                }
                            }
                            start()
                        }
                    }
                    true
                }
                else -> false
            }
        }
        windowManager.addView(bubble, bubbleParams)
        bubbleView = bubble

        // Clean dark-slate glass pill control bar
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding((12 * density).toInt(), (7 * density).toInt(), (12 * density).toInt(), (7 * density).toInt())
            background = GradientDrawable().apply {
                setColor(Color.argb(242, 15, 23, 42))
                cornerRadius = 26 * density
                setStroke((1.2f * density).toInt(), Color.parseColor("#3360A5FA"))
            }
            elevation = 14f
            visibility = View.GONE
        }

        fun makeMiniBtn(label: String, textColor: String, onClick: () -> Unit): TextView =
            TextView(this).apply {
                text = label
                textSize = 12f
                setTypeface(null, Typeface.BOLD)
                setTextColor(Color.parseColor(textColor))
                setPadding((10 * density).toInt(), (6 * density).toInt(), (10 * density).toInt(), (6 * density).toInt())
                setOnClickListener { onClick() }
            }

        bar.addView(makeMiniBtn("Ẩn/Hiện", "#FFFFFF") {
            overlayVisible = !overlayVisible
            overlayView?.visibility = if (overlayVisible) View.VISIBLE else View.GONE
        })
        bar.addView(makeMiniBtn("Quét lại", "#93C5FD") { triggerScreenScan() })
        bar.addView(makeMiniBtn("Sửa", "#FDE68A") { openFloatingEditor() })
        bar.addView(makeMiniBtn("Xóa", "#D4D4D8") {
            overlayView?.clear()
            overlayView?.visibility = View.GONE
            bar.visibility = View.GONE
        })
        bar.addView(makeMiniBtn("Tắt", "#FDA4AF") { stopSelf() })

        val statusBarResId = resources.getIdentifier("status_bar_height", "dimen", "android")
        val statusBarPx = if (statusBarResId > 0) resources.getDimensionPixelSize(statusBarResId) else (32 * density).toInt()
        val barParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
            y = statusBarPx + (12 * density).toInt()
        }
        windowManager.addView(bar, barParams)
        controlBar = bar
    }

    private fun triggerScreenScan() {
        if (isScanning) return
        isScanning = true

        serviceScope.launch {
            try {
                // Always stay in sync with the user's latest Offline / Server PC setting in MainActivity
                val prefs = getSharedPreferences("sudoku_prefs", Context.MODE_PRIVATE)
                offlineMode = prefs.getBoolean("offline_mode", offlineMode)
                prefs.getString("server_url", null)?.takeIf { it.isNotBlank() }?.let { serverUrl = it }

                bubbleView?.visibility = View.INVISIBLE
                controlBar?.visibility = View.GONE
                overlayView?.visibility = View.GONE
                delay(150)

                val bmp = captureScreenBitmap()
                bubbleView?.visibility = View.VISIBLE
                bubbleView?.text = "···"

                if (bmp == null) {
                    Toast.makeText(this@FloatingScannerService, "Chưa lấy được khung hình, hãy chạm lại.", Toast.LENGTH_SHORT).show()
                    bubbleView?.text = bubbleLabel
                    return@launch
                }

                val res = if (offlineMode) {
                    OfflineSudokuEngine.solveBitmap(
                        this@FloatingScannerService,
                        bmp,
                        forcedGridSize,
                        includeDebug = false,
                        renderBitmaps = false,
                    ).also {
                        bmp.recycle()
                    }
                } else {
                    val baos = ByteArrayOutputStream()
                    bmp.compress(Bitmap.CompressFormat.JPEG, 88, baos)
                    bmp.recycle()
                    ApiClient.solveImage(
                        baseUrl = serverUrl,
                        jpegBytes = baos.toByteArray(),
                        model = modelName,
                        includeDebug = false,
                        gridSize = forcedGridSize,
                    )
                }

                res.onSuccess { data ->
                    lastResponse = data
                    bubbleLabel = "${data.gridSize}×${data.gridSize}"
                    bubbleView?.text = bubbleLabel
                    when (data.status) {
                        "solved" -> {
                            overlayVisible = true
                            overlayView?.setAbsoluteScreenSpace(screenW, screenH)
                            overlayView?.updateSolution(
                                data.detectedBoard,
                                data.solvedBoard,
                                data.quadNormalized,
                                data.darkModeDetected,
                            )
                            overlayView?.visibility = View.VISIBLE
                            controlBar?.visibility = View.VISIBLE
                            val labelSolved = if (data.isKiller) "Killer (${data.killerCagesCount} lồng)" else "${data.gridSize}×${data.gridSize}"
                            Toast.makeText(
                                this@FloatingScannerService,
                                "Đã giải $labelSolved (${data.totalMs.toInt()} ms).",
                                Toast.LENGTH_SHORT,
                            ).show()
                        }
                        "invalid_board", "unsolvable", "killer_unsolvable" -> {
                            controlBar?.visibility = View.VISIBLE
                            Toast.makeText(
                                this@FloatingScannerService,
                                "Mở bảng sửa ${data.gridSize}×${data.gridSize}...",
                                Toast.LENGTH_SHORT,
                            ).show()
                            openFloatingEditor()
                        }
                        else -> {
                            Toast.makeText(
                                this@FloatingScannerService,
                                "Không thấy bảng Sudoku trên màn hình.",
                                Toast.LENGTH_SHORT,
                            ).show()
                        }
                    }
                }.onFailure { err ->
                    bubbleView?.text = bubbleLabel
                    val errText = if (offlineMode) {
                        "Lỗi giải Offline: ${err.javaClass.simpleName}: ${err.message ?: "không rõ nguyên nhân"}"
                    } else {
                        "Lỗi kết nối Server PC ($serverUrl): ${err.message ?: "không phản hồi"}"
                    }
                    Toast.makeText(
                        this@FloatingScannerService,
                        errText,
                        Toast.LENGTH_LONG,
                    ).show()
                }
            } finally {
                isScanning = false
            }
        }
    }

    private fun captureScreenBitmap(): Bitmap? {
        val reader = imageReader ?: return null
        val image = reader.acquireLatestImage() ?: return null
        return try {
            val plane = image.planes[0]
            val buffer = plane.buffer
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride
            val rowPadding = rowStride - pixelStride * screenW

            val padded = Bitmap.createBitmap(
                screenW + rowPadding / pixelStride,
                screenH,
                Bitmap.Config.ARGB_8888,
            )
            padded.copyPixelsFromBuffer(buffer)
            val cropped = Bitmap.createBitmap(padded, 0, 0, screenW, screenH)
            padded.recycle()

            val maxDim = maxOf(cropped.width, cropped.height)
            if (maxDim > 960) {
                val scale = 960f / maxDim
                Bitmap.createScaledBitmap(
                    cropped,
                    (cropped.width * scale).toInt(),
                    (cropped.height * scale).toInt(),
                    true,
                ).also { cropped.recycle() }
            } else {
                cropped
            }
        } catch (_: Exception) {
            null
        } finally {
            image.close()
        }
    }

    private fun openFloatingEditor() {
        val last = lastResponse ?: return
        val board = last.detectedBoard ?: return
        BoardEditorDialog.show(
            context = this,
            initialBoard = board,
            confidences = last.confidences,
            conflicts = last.conflicts,
            asSystemOverlay = true,
        ) { edited ->
            serviceScope.launch {
                val r = if (offlineMode || last.sessionId == "offline_local") {
                    OfflineSudokuEngine.reSolveOffline(edited)
                } else {
                    ApiClient.reSolve(serverUrl, last.sessionId, edited)
                }
                r.onSuccess { re ->
                    if (re.status == "solved" && re.solvedBoard != null) {
                        overlayVisible = true
                        overlayView?.updateSolution(
                            re.detectedBoard,
                            re.solvedBoard,
                            last.quadNormalized,
                            last.darkModeDetected,
                        )
                        overlayView?.visibility = View.VISIBLE
                        Toast.makeText(this@FloatingScannerService, "Đã cập nhật đáp án.", Toast.LENGTH_SHORT).show()
                    } else {
                        Toast.makeText(this@FloatingScannerService, "Bảng sửa vẫn còn lỗi (${re.status}).", Toast.LENGTH_SHORT).show()
                    }
                }.onFailure { err ->
                    Toast.makeText(this@FloatingScannerService, "Lỗi giải lại: ${err.message}", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    private fun removeOverlayViews() {
        listOfNotNull(overlayView, bubbleView, controlBar).forEach { v ->
            try {
                windowManager.removeView(v)
            } catch (_: Exception) {
            }
        }
        overlayView = null
        bubbleView = null
        controlBar = null
    }

    private fun releaseProjection() {
        virtualDisplay?.release()
        virtualDisplay = null
        imageReader?.close()
        imageReader = null
        mediaProjection?.stop()
        mediaProjection = null
    }

    override fun onDestroy() {
        super.onDestroy()
        serviceScope.cancel()
        removeOverlayViews()
        releaseProjection()
    }
}
