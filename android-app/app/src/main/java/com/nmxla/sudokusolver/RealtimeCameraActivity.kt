package com.nmxla.sudokusolver

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.view.View
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import org.json.JSONArray
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.lifecycleScope
import com.google.android.material.button.MaterialButton
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.hypot

/**
 * Live CameraX Realtime AR Sudoku Solver Activity.
 * Points the rear camera at any printed or handwritten Sudoku board and renders
 * perspective-aligned solutions directly over the live camera preview (Offline ONNX or Server LAN),
 * with optional Freeze/Lock, Torch toggle, and 1-tap Capture-for-Detail handoff back to MainActivity.
 */
class RealtimeCameraActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_OFFLINE_MODE = "extra_offline_mode"
        const val EXTRA_SERVER_URL = "extra_server_url"
        const val EXTRA_MODEL = "extra_model"
        const val EXTRA_GRID_SIZE = "extra_grid_size"
        const val EXTRA_CAPTURED_URI = "extra_captured_uri"
        const val EXTRA_LOCKED_BOARD_JSON = "extra_locked_board_json"
    }

    private lateinit var previewView: PreviewView
    private lateinit var ivFrozenFrame: ImageView
    private lateinit var arOverlayView: SudokuOverlayView
    private lateinit var tvArStatus: TextView
    private lateinit var btnArFreeze: MaterialButton
    private lateinit var btnArCaptureDetail: MaterialButton
    private lateinit var btnArTorch: MaterialButton

    private lateinit var cameraExecutor: ExecutorService
    private var boundCamera: Camera? = null
    private var torchEnabled = false
    private var frozen = false

    private var offlineMode = true
    private var serverUrl = ""
    private var modelName = "cnn"
    private var forcedGridSize: Int? = null

    private val isProcessing = AtomicBoolean(false)
    private var lastFrameStartedMs = 0L

    // Temporal EMA smoothing & solved-board persistence state
    private var smoothQuad: MutableList<Pair<Float, Float>>? = null
    private var lastSolvedBoard: Array<IntArray>? = null
    private var lastDetectedBoard: Array<IntArray>? = null
    private var lastGridSize = 9
    private var lastDarkMode = false
    private var lastIsKiller = false
    private var lastKillerCages = 0
    private var lastFoundAtMs = 0L
    private var lastSolvedAtMs = 0L
    private var trackFramesSinceFull = 0

    @Volatile
    private var latestFrameBitmap: Bitmap? = null
    @Volatile
    private var lastSolvedBitmap: Bitmap? = null
    private var lastSolvedQuad: List<Pair<Float, Float>>? = null
    private var lastSolvedFrameW = 0
    private var lastSolvedFrameH = 0

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.statusBarColor = Color.TRANSPARENT
        window.navigationBarColor = Color.TRANSPARENT
        WindowInsetsControllerCompat(window, window.decorView).apply {
            isAppearanceLightStatusBars = false
            isAppearanceLightNavigationBars = false
        }
        setContentView(R.layout.activity_realtime_camera)

        offlineMode = intent.getBooleanExtra(EXTRA_OFFLINE_MODE, true)
        serverUrl = intent.getStringExtra(EXTRA_SERVER_URL).orEmpty()
        modelName = intent.getStringExtra(EXTRA_MODEL) ?: "cnn"
        val g = intent.getIntExtra(EXTRA_GRID_SIZE, -1)
        forcedGridSize = if (g in 2..100) g else null

        previewView = findViewById(R.id.previewView)
        ivFrozenFrame = findViewById(R.id.ivFrozenFrame)
        arOverlayView = findViewById(R.id.arOverlayView)
        tvArStatus = findViewById(R.id.tvArStatus)
        btnArFreeze = findViewById(R.id.btnArFreeze)
        btnArCaptureDetail = findViewById(R.id.btnArCaptureDetail)
        btnArTorch = findViewById(R.id.btnArTorch)

        val arTopBar = findViewById<View>(R.id.arTopBar)
        val arBottomBar = findViewById<View>(R.id.arBottomBar)
        val baseTop = arTopBar.paddingTop
        val baseBot = arBottomBar.paddingBottom
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(android.R.id.content)) { _, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            arTopBar.setPadding(arTopBar.paddingLeft, baseTop + sys.top, arTopBar.paddingRight, arTopBar.paddingBottom)
            arBottomBar.setPadding(arBottomBar.paddingLeft, arBottomBar.paddingTop, arBottomBar.paddingRight, baseBot + sys.bottom)
            insets
        }

        cameraExecutor = Executors.newSingleThreadExecutor()

        findViewById<MaterialButton>(R.id.btnArBack).setOnClickListener { finish() }

        btnArTorch.setOnClickListener {
            torchEnabled = !torchEnabled
            boundCamera?.cameraControl?.enableTorch(torchEnabled)
            btnArTorch.text = if (torchEnabled) "Tắt đèn" else "Đèn"
        }

        btnArFreeze.setOnClickListener {
            frozen = !frozen
            btnArFreeze.text = if (frozen) "Tiếp tục soi" else "Khóa khung"
            if (frozen) {
                val lockedBmp = lastSolvedBitmap ?: latestFrameBitmap
                if (lockedBmp != null && !lockedBmp.isRecycled) {
                    ivFrozenFrame.setImageBitmap(lockedBmp)
                    ivFrozenFrame.visibility = View.VISIBLE
                }
                if (lastSolvedBoard != null && lastDetectedBoard != null && lastSolvedQuad != null) {
                    arOverlayView.setSourceFrameSize(lastSolvedFrameW, lastSolvedFrameH, fillCenter = true)
                    arOverlayView.updateSolution(lastDetectedBoard, lastSolvedBoard, lastSolvedQuad, lastDarkMode)
                    btnArCaptureDetail.text = "Mở đáp án đã khóa"
                }
                tvArStatus.text = "Đã khóa đáp án ${lastGridSize}×${lastGridSize}"
            } else {
                ivFrozenFrame.visibility = View.GONE
                ivFrozenFrame.setImageBitmap(null)
                btnArCaptureDetail.text = "Chụp chi tiết"
                tvArStatus.text = "Đang soi bảng Sudoku..."
            }
        }

        btnArCaptureDetail.setOnClickListener {
            captureCurrentFrameForDetail()
        }

        if (offlineMode) {
            lifecycleScope.launch(Dispatchers.Default) {
                runCatching { OfflineSudokuEngine.ensureInitialized(applicationContext) }
            }
        }

        startCameraX()
    }

    private fun startCameraX() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener(
            {
                val provider = future.get()
                val preview = Preview.Builder().build().also {
                    it.surfaceProvider = previewView.surfaceProvider
                }
                val analysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()

                analysis.setAnalyzer(cameraExecutor) { imageProxy ->
                    handleFrame(imageProxy)
                }

                try {
                    provider.unbindAll()
                    val groupBuilder = UseCaseGroup.Builder()
                        .addUseCase(preview)
                        .addUseCase(analysis)
                    previewView.viewPort?.let { groupBuilder.setViewPort(it) }
                    boundCamera = provider.bindToLifecycle(
                        this,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        groupBuilder.build(),
                    )
                } catch (e: Exception) {
                    Toast.makeText(this, "Không mở được camera: ${e.message}", Toast.LENGTH_LONG).show()
                    finish()
                }
            },
            ContextCompat.getMainExecutor(this),
        )
    }

    private fun handleFrame(imageProxy: ImageProxy) {
        val now = SystemClock.elapsedRealtime()
        if (frozen || !isProcessing.compareAndSet(false, true)) {
            imageProxy.close()
            return
        }
        val minInterval = if (offlineMode) 150L else 95L
        if (now - lastFrameStartedMs < minInterval) {
            isProcessing.set(false)
            imageProxy.close()
            return
        }
        lastFrameStartedMs = now

        val rotatedBmp = try {
            val raw = imageProxy.toBitmap()
            val crop = imageProxy.cropRect
            val cropped = if (crop.width() > 0 && crop.height() > 0 &&
                (crop.left > 0 || crop.top > 0 || crop.width() < raw.width || crop.height() < raw.height)
            ) {
                val cl = crop.left.coerceIn(0, raw.width - 1)
                val ct = crop.top.coerceIn(0, raw.height - 1)
                val cw = crop.width().coerceIn(1, raw.width - cl)
                val ch = crop.height().coerceIn(1, raw.height - ct)
                Bitmap.createBitmap(raw, cl, ct, cw, ch).also { raw.recycle() }
            } else {
                raw
            }
            val rot = imageProxy.imageInfo.rotationDegrees
            if (rot != 0) {
                val m = Matrix().apply { postRotate(rot.toFloat()) }
                Bitmap.createBitmap(cropped, 0, 0, cropped.width, cropped.height, m, true).also {
                    cropped.recycle()
                }
            } else {
                cropped
            }
        } catch (_: Exception) {
            null
        } finally {
            imageProxy.close()
        }

        if (rotatedBmp == null) {
            isProcessing.set(false)
            return
        }

        // Keep a fresh copy for 1-tap "Chụp chi tiết"
        val oldCopy = latestFrameBitmap
        latestFrameBitmap = rotatedBmp.copy(Bitmap.Config.ARGB_8888, false)
        oldCopy?.recycle()

        val frameW = rotatedBmp.width
        val frameH = rotatedBmp.height

        lifecycleScope.launch {
            try {
                val hasLocked = lastSolvedBoard != null &&
                    (SystemClock.elapsedRealtime() - lastSolvedAtMs) < 3500L &&
                    trackFramesSinceFull < 4

                val result = if (offlineMode) {
                    OfflineSudokuEngine.solveBitmapRealtime(
                        context = applicationContext,
                        inputBitmap = rotatedBmp,
                        forcedGridSize = forcedGridSize,
                        trackOnly = hasLocked,
                    )
                } else {
                    val jpeg = withContext(Dispatchers.Default) {
                        val baos = ByteArrayOutputStream()
                        rotatedBmp.compress(Bitmap.CompressFormat.JPEG, 78, baos)
                        baos.toByteArray()
                    }
                    ApiClient.solveFrameRealtime(
                        baseUrl = serverUrl,
                        jpegBytes = jpeg,
                        model = modelName,
                        gridSize = forcedGridSize,
                        trackOnly = hasLocked,
                    )
                }

                result.onSuccess { res ->
                    applyRealtimeResult(res, frameW, frameH, rotatedBmp)
                }.onFailure { err ->
                    if (!frozen) {
                        tvArStatus.text = if (offlineMode) {
                            "Lỗi Offline AR: ${err.message ?: err.javaClass.simpleName}"
                        } else {
                            "Lỗi kết nối Server PC: ${err.message ?: "không phản hồi"}"
                        }
                    }
                }
            } finally {
                rotatedBmp.recycle()
                isProcessing.set(false)
            }
        }
    }

    private fun maxQuadShift(
        a: List<Pair<Float, Float>>?,
        b: List<Pair<Float, Float>>?,
    ): Float {
        if (a == null || b == null || a.size != 4 || b.size != 4) return 1f
        var m = 0f
        for (i in 0 until 4) {
            val d = hypot(a[i].first - b[i].first, a[i].second - b[i].second)
            if (d > m) m = d
        }
        return m
    }

    private fun applyRealtimeResult(
        res: RealtimeFrameResponse,
        frameW: Int,
        frameH: Int,
        sourceBmp: Bitmap,
    ) {
        if (frozen) return
        val now = SystemClock.elapsedRealtime()
        arOverlayView.setSourceFrameSize(frameW, frameH, fillCenter = true)

        if (res.found && res.quadNormalized != null && res.quadNormalized.size == 4) {
            val jump = maxQuadShift(smoothQuad, res.quadNormalized)
            smoothQuad = if (smoothQuad == null || jump > 0.14f) {
                res.quadNormalized.toMutableList()
            } else {
                val alpha = 0.40f
                MutableList(4) { i ->
                    val old = smoothQuad!![i]
                    val cur = res.quadNormalized[i]
                    Pair(
                        old.first + alpha * (cur.first - old.first),
                        old.second + alpha * (cur.second - old.second),
                    )
                }
            }
            lastFoundAtMs = now
            lastDarkMode = res.darkModeDetected
            val ms = res.elapsedMs.toInt()
            val modeTag = if (offlineMode) "Offline" else "Server"

            if (res.status == "tracked" && lastSolvedBoard != null && lastDetectedBoard != null) {
                trackFramesSinceFull++
                if (jump > 0.07f) trackFramesSinceFull = 99
                arOverlayView.updateSolution(lastDetectedBoard, lastSolvedBoard, smoothQuad, lastDarkMode)
                val tag = if (lastIsKiller) "Killer (${lastKillerCages} lồng)" else "${lastGridSize}×${lastGridSize}"
                tvArStatus.text = "Đã giải $tag · AR trực tiếp · ${ms} ms ($modeTag)"
            } else if (res.status == "solved" && res.solvedBoard != null && res.detectedBoard != null) {
                lastGridSize = res.gridSize
                lastDetectedBoard = res.detectedBoard
                lastSolvedBoard = res.solvedBoard
                lastIsKiller = res.isKiller
                lastKillerCages = res.killerCagesCount
                lastSolvedAtMs = now
                trackFramesSinceFull = 0
                if (!sourceBmp.isRecycled) {
                    val prevSolved = lastSolvedBitmap
                    lastSolvedBitmap = sourceBmp.copy(Bitmap.Config.ARGB_8888, false)
                    lastSolvedQuad = res.quadNormalized.toList()
                    lastSolvedFrameW = frameW
                    lastSolvedFrameH = frameH
                    if (prevSolved != null && prevSolved !== lastSolvedBitmap) prevSolved.recycle()
                }
                arOverlayView.updateSolution(lastDetectedBoard, lastSolvedBoard, smoothQuad, lastDarkMode)
                val tag = if (lastIsKiller) "Killer (${lastKillerCages} lồng)" else "${lastGridSize}×${lastGridSize}"
                tvArStatus.text = "Đã giải $tag · AR trực tiếp · ${ms} ms ($modeTag)"
            } else {
                trackFramesSinceFull = 0
                if (lastSolvedBoard != null && now - lastSolvedAtMs < 1300L) {
                    arOverlayView.updateSolution(lastDetectedBoard, lastSolvedBoard, smoothQuad, lastDarkMode)
                } else {
                    lastSolvedBoard = null
                    lastDetectedBoard = null
                    arOverlayView.updateScanningQuad(smoothQuad, lastDarkMode)
                    tvArStatus.text = if (res.isKiller) {
                        "Đã thấy Killer Sudoku (${res.killerCagesCount} lồng) — đang đọc tổng lồng..."
                    } else {
                        "Đã thấy bảng ${res.gridSize}×${res.gridSize} — đang đọc số..."
                    }
                }
            }
        } else {
            val holdMs = if (lastSolvedBoard != null) 1200L else 450L
            if (now - lastFoundAtMs > holdMs) {
                smoothQuad = null
                lastSolvedBoard = null
                lastDetectedBoard = null
                arOverlayView.clear()
                tvArStatus.text = "Đưa camera vào bảng Sudoku..."
            }
        }
    }

    private fun encodeBoardJson(board: Array<IntArray>): String {
        val outer = JSONArray()
        for (row in board) {
            val inner = JSONArray()
            for (v in row) inner.put(v)
            outer.put(inner)
        }
        return outer.toString()
    }

    private fun captureCurrentFrameForDetail() {
        val hasLockedSol = lastSolvedBoard != null && lastDetectedBoard != null &&
            (frozen || (SystemClock.elapsedRealtime() - lastSolvedAtMs) < 1800L)
        val bmp = if (hasLockedSol && lastSolvedBitmap != null && !lastSolvedBitmap!!.isRecycled) {
            lastSolvedBitmap
        } else {
            latestFrameBitmap
        }
        if (bmp == null || bmp.isRecycled) {
            Toast.makeText(this, "Camera chưa sẵn sàng, thử lại sau 1 giây.", Toast.LENGTH_SHORT).show()
            return
        }
        val file = File(cacheDir, "sudoku_ar_detail_${System.currentTimeMillis()}.jpg")
        try {
            FileOutputStream(file).use { out ->
                bmp.compress(Bitmap.CompressFormat.JPEG, 94, out)
            }
            val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
            val resultIntent = Intent().putExtra(EXTRA_CAPTURED_URI, uri.toString())
            if (hasLockedSol && lastDetectedBoard != null) {
                resultIntent.putExtra(EXTRA_LOCKED_BOARD_JSON, encodeBoardJson(lastDetectedBoard!!))
            }
            setResult(Activity.RESULT_OK, resultIntent)
            finish()
        } catch (e: Exception) {
            Toast.makeText(this, "Không lưu được khung hình: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        latestFrameBitmap?.recycle()
        latestFrameBitmap = null
        lastSolvedBitmap?.recycle()
        lastSolvedBitmap = null
    }
}
