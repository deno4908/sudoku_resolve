package com.nmxla.sudokusolver

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.app.Dialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Typeface
import android.media.ExifInterface
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.provider.Settings
import android.util.Base64
import android.view.Gravity
import android.view.View
import android.view.Window
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import android.widget.ViewFlipper
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.lifecycleScope
import com.google.android.material.bottomnavigation.BottomNavigationView
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.chip.Chip
import com.google.android.material.chip.ChipGroup
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.textfield.TextInputEditText
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import org.json.JSONArray
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var tvTopServerPill: TextView
    private lateinit var tvHomeModeBadge: TextView
    private lateinit var progressBar: LinearProgressIndicator
    private lateinit var tabFlipper: ViewFlipper
    private lateinit var bottomNav: BottomNavigationView

    private lateinit var toggleModel: MaterialButtonToggleGroup
    private lateinit var chipGroupGrid: ChipGroup
    private lateinit var tvResultStatus: TextView
    private lateinit var cardResult: View
    private lateinit var tvMetricGrid: TextView
    private lateinit var tvMetricSpeed: TextView
    private lateinit var tvMetricConf: TextView
    private lateinit var toggleViewMode: MaterialButtonToggleGroup
    private lateinit var compareView: BeforeAfterCompareView
    private lateinit var ivResult: ImageView
    private lateinit var tvViewerHint: TextView
    private lateinit var btnEditBoard: MaterialButton

    private lateinit var cardDebugEmpty: View
    private lateinit var tvDebugEmpty: TextView
    private lateinit var cardTimingBreakdown: View
    private lateinit var tvTimingSummary: TextView
    private lateinit var debugContainer: LinearLayout

    private lateinit var toggleEngineMode: MaterialButtonToggleGroup
    private lateinit var cardServerConfig: View
    private lateinit var etServerUrl: TextInputEditText
    private lateinit var tvHealthStatus: TextView

    private var cameraPhotoUri: Uri? = null
    private var pendingCameraAction: String = "capture" // "capture" | "realtime"
    private var lastResponse: SolveResponse? = null
    private var currentOriginalB64: String? = null
    private var currentOverlayB64: String? = null
    private var currentWarpedB64: String? = null
    private var currentOcrB64: String? = null
    private var currentDisplayedBitmap: Bitmap? = null
    private var viewMode: String = "compare"
    private var offlineModeFlag: Boolean = true

    private val prefs by lazy { getSharedPreferences("sudoku_prefs", Context.MODE_PRIVATE) }

    private val requestNotifPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { startFloatingFlow() }

    private val requestCameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) {
            if (pendingCameraAction == "realtime") launchRealtimeCamera()
            else launchCamera()
        } else {
            Toast.makeText(this, "Cần quyền Camera để soi hoặc chụp Sudoku.", Toast.LENGTH_SHORT).show()
        }
    }

    private val realtimeCameraLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { res ->
        if (res.resultCode == Activity.RESULT_OK) {
            val uriStr = res.data?.getStringExtra(RealtimeCameraActivity.EXTRA_CAPTURED_URI)
            val lockedJson = res.data?.getStringExtra(RealtimeCameraActivity.EXTRA_LOCKED_BOARD_JSON)
            val lockedBoard = lockedJson?.let { parseBoardJson(it) }
            if (!uriStr.isNullOrBlank()) {
                solveImageFromUri(Uri.parse(uriStr), lockedBoard)
            }
        }
    }

    private fun parseBoardJson(raw: String): Array<IntArray>? = runCatching {
        val arr = JSONArray(raw)
        Array(arr.length()) { r ->
            val row = arr.getJSONArray(r)
            IntArray(row.length()) { c -> row.getInt(c) }
        }
    }.getOrNull()

    private fun boardsEqual(a: Array<IntArray>?, b: Array<IntArray>?): Boolean {
        if (a == null || b == null || a.size != b.size) return false
        for (r in a.indices) {
            if (!a[r].contentEquals(b[r])) return false
        }
        return true
    }

    private val takePictureLauncher = registerForActivityResult(
        ActivityResultContracts.TakePicture(),
    ) { ok ->
        val uri = cameraPhotoUri
        if (ok && uri != null) solveImageFromUri(uri)
    }

    private val pickGalleryLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent(),
    ) { uri ->
        if (uri != null) solveImageFromUri(uri)
    }

    private val overlayPermLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) {
        if (Settings.canDrawOverlays(this)) {
            requestScreenCapture()
        } else {
            Toast.makeText(this, "Cần bật quyền hiển thị trên ứng dụng khác.", Toast.LENGTH_LONG).show()
        }
    }

    private val screenCaptureLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { res ->
        if (res.resultCode == Activity.RESULT_OK && res.data != null) {
            savePrefs()
            val svcIntent = Intent(this, FloatingScannerService::class.java).apply {
                putExtra(FloatingScannerService.EXTRA_RESULT_CODE, res.resultCode)
                putExtra(FloatingScannerService.EXTRA_RESULT_DATA, res.data)
                putExtra(FloatingScannerService.EXTRA_SERVER_URL, currentServerUrl())
                putExtra(FloatingScannerService.EXTRA_MODEL, currentModel())
                putExtra(FloatingScannerService.EXTRA_OFFLINE_MODE, isOfflineMode())
                selectedGridSize()?.let { putExtra(FloatingScannerService.EXTRA_GRID_SIZE, it) }
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                startForegroundService(svcIntent)
            } else {
                startService(svcIntent)
            }
            moveTaskToBack(true)
        } else {
            Toast.makeText(this, "Đã hủy cấp quyền chụp màn hình.", Toast.LENGTH_SHORT).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        val savedTheme = getSharedPreferences("sudoku_prefs", Context.MODE_PRIVATE)
            .getInt("theme_mode", AppCompatDelegate.MODE_NIGHT_FOLLOW_SYSTEM)
        if (AppCompatDelegate.getDefaultNightMode() != savedTheme) {
            AppCompatDelegate.setDefaultNightMode(savedTheme)
        }
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.statusBarColor = Color.TRANSPARENT
        window.navigationBarColor = Color.TRANSPARENT
        val isNight = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
        WindowInsetsControllerCompat(window, window.decorView).apply {
            isAppearanceLightStatusBars = !isNight
            isAppearanceLightNavigationBars = !isNight
        }
        setContentView(R.layout.activity_main)

        tvTopServerPill = findViewById(R.id.tvTopServerPill)
        tvHomeModeBadge = findViewById(R.id.tvHomeModeBadge)
        progressBar = findViewById(R.id.progressBar)
        tabFlipper = findViewById(R.id.tabFlipper)
        bottomNav = findViewById(R.id.bottomNav)

        toggleModel = findViewById(R.id.toggleModel)
        chipGroupGrid = findViewById(R.id.chipGroupGrid)
        tvResultStatus = findViewById(R.id.tvResultStatus)
        cardResult = findViewById(R.id.cardResult)
        tvMetricGrid = findViewById(R.id.tvMetricGrid)
        tvMetricSpeed = findViewById(R.id.tvMetricSpeed)
        tvMetricConf = findViewById(R.id.tvMetricConf)
        toggleViewMode = findViewById(R.id.toggleViewMode)
        compareView = findViewById(R.id.compareView)
        ivResult = findViewById(R.id.ivResult)
        tvViewerHint = findViewById(R.id.tvViewerHint)
        btnEditBoard = findViewById(R.id.btnEditBoard)

        cardDebugEmpty = findViewById(R.id.cardDebugEmpty)
        tvDebugEmpty = findViewById(R.id.tvDebugEmpty)
        cardTimingBreakdown = findViewById(R.id.cardTimingBreakdown)
        tvTimingSummary = findViewById(R.id.tvTimingSummary)
        debugContainer = findViewById(R.id.debugContainer)

        toggleEngineMode = findViewById(R.id.toggleEngineMode)
        cardServerConfig = findViewById(R.id.cardServerConfig)
        etServerUrl = findViewById(R.id.etServerUrl)
        tvHealthStatus = findViewById(R.id.tvHealthStatus)

        // Edge-to-edge safe insets (exact 1x padding on Android 8–15, zero double-padding!)
        val topHeaderBar = findViewById<View>(R.id.topHeaderBar)
        val baseTopPad = topHeaderBar.paddingTop
        ViewCompat.setOnApplyWindowInsetsListener(topHeaderBar) { v, insets ->
            val topInset = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()).top
            v.setPadding(v.paddingLeft, baseTopPad + topInset, v.paddingRight, v.paddingBottom)
            insets
        }
        ViewCompat.setOnApplyWindowInsetsListener(bottomNav) { v, insets ->
            val botInset = insets.getInsets(WindowInsetsCompat.Type.systemBars()).bottom
            v.setPadding(v.paddingLeft, v.paddingTop, v.paddingRight, botInset)
            WindowInsetsCompat.CONSUMED
        }

        etServerUrl.setText(prefs.getString("server_url", "http://192.168.1.10:8000"))
        offlineModeFlag = prefs.getBoolean("offline_mode", true)
        toggleEngineMode.check(if (offlineModeFlag) R.id.btnEngineOffline else R.id.btnEngineServer)
        toggleEngineMode.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            offlineModeFlag = (checkedId != R.id.btnEngineServer)
            savePrefs()
            checkServerHealth()
        }

        bottomNav.setOnItemSelectedListener { item ->
            tabFlipper.displayedChild = when (item.itemId) {
                R.id.nav_scan -> 0
                R.id.nav_lab -> 1
                R.id.nav_server -> 2
                else -> 0
            }
            true
        }

        tvTopServerPill.setOnClickListener { bottomNav.selectedItemId = R.id.nav_server }
        tvHomeModeBadge.setOnClickListener { bottomNav.selectedItemId = R.id.nav_server }

        findViewById<ImageButton>(R.id.btnThemeToggle).setOnClickListener {
            val isCurrentlyNight = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
            val nextMode = if (isCurrentlyNight) AppCompatDelegate.MODE_NIGHT_NO else AppCompatDelegate.MODE_NIGHT_YES
            prefs.edit().putInt("theme_mode", nextMode).apply()
            AppCompatDelegate.setDefaultNightMode(nextMode)
        }

        findViewById<Chip>(R.id.chipUrlAdb).setOnClickListener {
            etServerUrl.setText("http://127.0.0.1:8000")
            checkServerHealth()
        }
        findViewById<Chip>(R.id.chipUrlEmu).setOnClickListener {
            etServerUrl.setText("http://10.0.2.2:8000")
            checkServerHealth()
        }
        findViewById<Chip>(R.id.chipUrlLan).setOnClickListener {
            etServerUrl.setText("http://192.168.1.10:8000")
            checkServerHealth()
        }

        findViewById<MaterialButton>(R.id.btnCheckHealth).setOnClickListener { checkServerHealth() }

        findViewById<MaterialButton>(R.id.btnStartFloating).setOnClickListener {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
            ) {
                requestNotifPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
            } else {
                startFloatingFlow()
            }
        }

        findViewById<MaterialButton>(R.id.btnStopFloating).setOnClickListener {
            stopService(Intent(this, FloatingScannerService::class.java))
            Toast.makeText(this, "Đã tắt nút nổi.", Toast.LENGTH_SHORT).show()
        }

        findViewById<MaterialButton>(R.id.btnRealtimeCamera).setOnClickListener {
            pendingCameraAction = "realtime"
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                launchRealtimeCamera()
            } else {
                requestCameraPermission.launch(Manifest.permission.CAMERA)
            }
        }

        findViewById<MaterialButton>(R.id.btnCamera).setOnClickListener {
            pendingCameraAction = "capture"
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                launchCamera()
            } else {
                requestCameraPermission.launch(Manifest.permission.CAMERA)
            }
        }

        findViewById<MaterialButton>(R.id.btnGallery).setOnClickListener {
            pickGalleryLauncher.launch("image/*")
        }

        findViewById<MaterialButton>(R.id.btnManualBoard).setOnClickListener {
            openManualBlankBoard()
        }

        findViewById<MaterialButton>(R.id.btnDemoSamples).setOnClickListener {
            openDemoSamplePicker()
        }

        toggleViewMode.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            viewMode = when (checkedId) {
                R.id.btnViewCompare -> "compare"
                R.id.btnViewWarped -> "warped"
                R.id.btnViewOcr -> "ocr"
                else -> "overlay"
            }
            refreshDisplayedImage()
        }

        ivResult.setOnClickListener {
            currentDisplayedBitmap?.let { bmp ->
                showFullscreenImage(bmp, "Kết quả giải Sudoku")
            }
        }

        btnEditBoard.setOnClickListener { openBoardEditor() }
        findViewById<MaterialButton>(R.id.btnCopyBoard).setOnClickListener { copySolvedBoardToClipboard() }
        findViewById<MaterialButton>(R.id.btnSaveImage).setOnClickListener { saveCurrentImageToGallery() }

        checkServerHealth()
        // Pre-warm OpenCV + v8 Fast ONNX in background right at app launch so first scan is instant!
        if (isOfflineMode()) {
            lifecycleScope.launch(Dispatchers.Default) {
                runCatching { OfflineSudokuEngine.ensureInitialized(applicationContext) }
            }
        }
    }

    private fun currentServerUrl(): String = etServerUrl.text?.toString()?.trim().orEmpty()

    private fun isOfflineMode(): Boolean = offlineModeFlag

    private fun currentModel(): String =
        if (toggleModel.checkedButtonId == R.id.btnModelKnn) "knn" else "cnn"

    private fun selectedGridSize(): Int? = when (chipGroupGrid.checkedChipId) {
        R.id.chipGrid3 -> 3
        R.id.chipGrid4 -> 4
        R.id.chipGrid6 -> 6
        R.id.chipGrid9 -> 9
        R.id.chipGrid12 -> 12
        R.id.chipGrid16 -> 16
        else -> null
    }

    private fun savePrefs() {
        prefs.edit()
            .putString("server_url", currentServerUrl())
            .putBoolean("offline_mode", isOfflineMode())
            .apply()
    }

    private fun checkServerHealth() {
        savePrefs()
        if (isOfflineMode()) {
            tvTopServerPill.text = "● Offline"
            tvTopServerPill.setBackgroundResource(R.drawable.bg_pill_ok)
            tvTopServerPill.setTextColor(ContextCompat.getColor(this, R.color.status_ok))
            tvHomeModeBadge.text = "Offline · v8"
            tvHomeModeBadge.setBackgroundResource(R.drawable.bg_pill_badge)
            tvHomeModeBadge.setTextColor(ContextCompat.getColor(this, R.color.accent_cobalt))
            tvHealthStatus.setBackgroundResource(R.drawable.bg_status_ok)
            tvHealthStatus.text = "Đang chạy 100% Offline trên điện thoại\nOpenCV Android + AI v8 2-Stage Cascade + Killer Solver"
            tvHealthStatus.setTextColor(ContextCompat.getColor(this, R.color.status_ok))
            cardServerConfig.alpha = 0.58f
            lifecycleScope.launch(Dispatchers.Default) {
                runCatching { OfflineSudokuEngine.ensureInitialized(applicationContext) }
            }
            return
        }
        cardServerConfig.alpha = 1.0f
        tvHomeModeBadge.text = "Server PC"
        tvHomeModeBadge.setBackgroundResource(R.drawable.bg_pill_warn)
        tvHomeModeBadge.setTextColor(ContextCompat.getColor(this, R.color.status_warn))
        tvHealthStatus.setBackgroundResource(R.drawable.bg_metric_chip)
        tvHealthStatus.text = "Đang kiểm tra kết nối tới ${currentServerUrl()}..."
        tvHealthStatus.setTextColor(ContextCompat.getColor(this, R.color.ink_muted))
        tvTopServerPill.text = "● Kết nối..."
        tvTopServerPill.setBackgroundResource(R.drawable.bg_pill_warn)
        tvTopServerPill.setTextColor(ContextCompat.getColor(this, R.color.status_warn))
        lifecycleScope.launch {
            val res = ApiClient.checkHealth(currentServerUrl())
            res.onSuccess { info ->
                val cnnAccStr = info.cnnValAcc?.let { String.format(Locale.US, "%.2f%%", it * 100.0) } ?: "99.82%"
                val knnAccStr = info.knnValAcc?.let { String.format(Locale.US, "%.2f%%", it * 100.0) } ?: "98.08%"
                tvTopServerPill.text = "● Server"
                tvTopServerPill.setBackgroundResource(R.drawable.bg_pill_ok)
                tvTopServerPill.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.status_ok))
                tvHomeModeBadge.text = "Server · OK"
                tvHomeModeBadge.setBackgroundResource(R.drawable.bg_pill_ok)
                tvHomeModeBadge.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.status_ok))
                tvHealthStatus.setBackgroundResource(R.drawable.bg_status_ok)
                tvHealthStatus.text = "Đã kết nối máy chủ\nThiết bị: ${info.device}\nCNN: ${info.cnnLabel} ($cnnAccStr)\nKNN: HOG + Pixel ($knnAccStr)"
                tvHealthStatus.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.status_ok))
            }.onFailure { err ->
                tvTopServerPill.text = "● Lỗi PC"
                tvTopServerPill.setBackgroundResource(R.drawable.bg_pill_err)
                tvTopServerPill.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.status_err))
                tvHomeModeBadge.text = "Lỗi Server"
                tvHomeModeBadge.setBackgroundResource(R.drawable.bg_pill_err)
                tvHomeModeBadge.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.status_err))
                tvHealthStatus.setBackgroundResource(R.drawable.bg_status_err)
                tvHealthStatus.text = "Không kết nối được máy chủ (${currentServerUrl()}): ${err.message}\n(Chuyển sang 'Offline trên máy' ở phía trên để giải không cần PC)"
                tvHealthStatus.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.status_err))
            }
        }
    }

    private fun startFloatingFlow() {
        savePrefs()
        if (!Settings.canDrawOverlays(this)) {
            Toast.makeText(this, "Hãy bật quyền hiển thị trên ứng dụng khác cho Sudoku Solver.", Toast.LENGTH_LONG).show()
            val intent = Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName"))
            overlayPermLauncher.launch(intent)
            return
        }
        requestScreenCapture()
    }

    private fun requestScreenCapture() {
        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        screenCaptureLauncher.launch(mpm.createScreenCaptureIntent())
    }

    private fun launchRealtimeCamera() {
        savePrefs()
        val intent = Intent(this, RealtimeCameraActivity::class.java).apply {
            putExtra(RealtimeCameraActivity.EXTRA_OFFLINE_MODE, isOfflineMode())
            putExtra(RealtimeCameraActivity.EXTRA_SERVER_URL, currentServerUrl())
            putExtra(RealtimeCameraActivity.EXTRA_MODEL, currentModel())
            selectedGridSize()?.let { putExtra(RealtimeCameraActivity.EXTRA_GRID_SIZE, it) }
        }
        realtimeCameraLauncher.launch(intent)
    }

    private fun launchCamera() {
        val photoFile = File(cacheDir, "sudoku_cam_${System.currentTimeMillis()}.jpg")
        val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", photoFile)
        cameraPhotoUri = uri
        takePictureLauncher.launch(uri)
    }

    private fun solveImageFromUri(uri: Uri, lockedDetectedBoard: Array<IntArray>? = null) {
        savePrefs()
        progressBar.visibility = View.VISIBLE
        tvResultStatus.visibility = View.GONE

        lifecycleScope.launch {
            try {
                val res = if (isOfflineMode()) {
                    val bmp = readBitmapFromUri(uri) ?: error("Không đọc được tệp ảnh")
                    OfflineSudokuEngine.solveBitmap(this@MainActivity, bmp, selectedGridSize(), includeDebug = true).also {
                        bmp.recycle()
                    }
                } else {
                    val bytes = readCompressedJpeg(uri) ?: error("Không đọc được tệp ảnh")
                    ApiClient.solveImage(
                        baseUrl = currentServerUrl(),
                        jpegBytes = bytes,
                        model = currentModel(),
                        includeDebug = true,
                        gridSize = selectedGridSize(),
                    )
                }
                res.onSuccess { rawData ->
                    var data = rawData
                    // Consistency guard for Camera AR Lock: preserve the exact verified locked AR solution!
                    if (lockedDetectedBoard != null &&
                        (data.status != "solved" || !boardsEqual(data.detectedBoard, lockedDetectedBoard))
                    ) {
                        val reRes = if (isOfflineMode() || data.sessionId == "offline_local") {
                            OfflineSudokuEngine.reSolveOffline(lockedDetectedBoard)
                        } else {
                            ApiClient.reSolve(currentServerUrl(), data.sessionId, lockedDetectedBoard)
                        }
                        reRes.onSuccess { re ->
                            if (re.status == "solved" && re.solvedBoard != null) {
                                data = data.copy(
                                    status = re.status,
                                    gridSize = re.gridSize,
                                    detectedBoard = re.detectedBoard,
                                    solvedBoard = re.solvedBoard,
                                    conflicts = re.conflicts,
                                    overlayImageBase64 = re.overlayImageBase64 ?: data.overlayImageBase64,
                                    warpedSolvedBase64 = re.warpedSolvedBase64 ?: data.warpedSolvedBase64,
                                )
                            }
                        }
                    }
                    lastResponse = data
                    currentOriginalB64 = data.originalImageBase64
                    currentOverlayB64 = data.overlayImageBase64
                    currentWarpedB64 = data.warpedSolvedBase64
                    currentOcrB64 = data.debugSteps["step6_ocr_grid"]
                    if (!currentOriginalB64.isNullOrBlank() && !currentOverlayB64.isNullOrBlank() && data.status == "solved") {
                        viewMode = "compare"
                        toggleViewMode.check(R.id.btnViewCompare)
                    } else {
                        viewMode = "overlay"
                        toggleViewMode.check(R.id.btnViewOverlay)
                    }
                    renderResult(data)
                }.onFailure { err ->
                    tvResultStatus.visibility = View.VISIBLE
                    tvResultStatus.setBackgroundResource(R.drawable.bg_status_err)
                    tvResultStatus.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.status_err))
                    tvResultStatus.text = if (isOfflineMode()) {
                        "Lỗi xử lý Offline: ${err.javaClass.simpleName}: ${err.message ?: "không rõ nguyên nhân"}"
                    } else {
                        "Lỗi kết nối Server PC (${currentServerUrl()}): ${err.message ?: "không phản hồi"}"
                    }
                }
            } catch (e: Exception) {
                tvResultStatus.visibility = View.VISIBLE
                tvResultStatus.setBackgroundResource(R.drawable.bg_status_err)
                tvResultStatus.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.status_err))
                tvResultStatus.text = "Lỗi ảnh: ${e.message}"
            } finally {
                progressBar.visibility = View.GONE
            }
        }
    }

    private fun readBitmapFromUri(uri: Uri): Bitmap? {
        val decodeOpts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val raw = contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, decodeOpts)
        } ?: return null
        val rotDeg = runCatching {
            contentResolver.openInputStream(uri)?.use { ins ->
                when (ExifInterface(ins).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                    ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                    ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                    ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                    else -> 0f
                }
            } ?: 0f
        }.getOrDefault(0f)
        if (rotDeg == 0f) return raw
        val m = Matrix().apply { postRotate(rotDeg) }
        return Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true).also { raw.recycle() }
    }

    private fun readCompressedJpeg(uri: Uri): ByteArray? {
        val bmp = readBitmapFromUri(uri) ?: return null

        val maxDim = maxOf(bmp.width, bmp.height)
        val scaled = if (maxDim > 1600) {
            val s = 1600f / maxDim
            Bitmap.createScaledBitmap(bmp, (bmp.width * s).toInt(), (bmp.height * s).toInt(), true).also { bmp.recycle() }
        } else bmp

        val out = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, 90, out)
        scaled.recycle()
        return out.toByteArray()
    }

    private fun decodeBase64Bitmap(b64: String?): Bitmap? {
        if (b64.isNullOrBlank()) return null
        val bytes = Base64.decode(b64, Base64.DEFAULT)
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
    }

    private fun refreshDisplayedImage() {
        if (viewMode == "compare") {
            val origBmp = decodeBase64Bitmap(currentOriginalB64)
            val ovBmp = decodeBase64Bitmap(currentOverlayB64 ?: currentWarpedB64)
            if (origBmp != null && ovBmp != null) {
                currentDisplayedBitmap = ovBmp
                compareView.setImages(origBmp, ovBmp)
                compareView.visibility = View.VISIBLE
                ivResult.visibility = View.GONE
                tvViewerHint.text = "Kéo thanh ↔ sang trái/phải để so sánh Ảnh gốc & Đáp án"
                return
            }
        }
        compareView.visibility = View.GONE
        val b64 = when (viewMode) {
            "warped" -> currentWarpedB64 ?: currentOverlayB64
            "ocr" -> currentOcrB64 ?: currentOverlayB64
            else -> currentOverlayB64 ?: currentWarpedB64
        }
        val bmp = decodeBase64Bitmap(b64)
        if (bmp != null) {
            currentDisplayedBitmap = bmp
            ivResult.setImageBitmap(bmp)
            ivResult.visibility = View.VISIBLE
            tvViewerHint.text = "Chạm vào ảnh để xem toàn màn hình"
        }
    }

    private fun openManualBlankBoard() {
        val n = selectedGridSize() ?: 9
        val blank = Array(n) { IntArray(n) }
        val isNight = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
        BoardEditorDialog.show(
            context = this,
            initialBoard = blank,
            asSystemOverlay = false,
            titleText = "Nhập đề Sudoku ${n}×${n}",
            positiveLabel = "Giải ngay",
        ) { entered ->
            progressBar.visibility = View.VISIBLE
            lifecycleScope.launch {
                val res = OfflineSudokuEngine.solveManualBoardOffline(entered, darkMode = isNight)
                res.onSuccess { data ->
                    lastResponse = data
                    currentOriginalB64 = data.originalImageBase64
                    currentOverlayB64 = data.overlayImageBase64
                    currentWarpedB64 = data.warpedSolvedBase64
                    currentOcrB64 = null
                    viewMode = if (data.status == "solved") "compare" else "overlay"
                    toggleViewMode.check(if (viewMode == "compare") R.id.btnViewCompare else R.id.btnViewOverlay)
                    renderResult(data)
                }.onFailure { err ->
                    Toast.makeText(this@MainActivity, "Lỗi giải bảng: ${err.message}", Toast.LENGTH_SHORT).show()
                }
                progressBar.visibility = View.GONE
            }
        }
    }

    private fun openDemoSamplePicker() {
        val items = arrayOf(
            "Sudoku 4×4 Mini (Tự nhận diện 4×4)",
            "Sudoku 6×6 (Tự nhận diện 6×6)",
            "Sudoku 9×9 Cổ điển (Sáng)",
            "Sudoku 9×9 Dark Mode (Nền tối)",
            "Siêu lưới 16×16 (256 ô, số 1..16)",
        )
        val keys = arrayOf("demo_4x4", "demo_6x6", "demo_9x9_classic", "demo_9x9_dark", "demo_16x16")
        AlertDialog.Builder(this)
            .setTitle("Chạy thử toàn bộ pipeline CV + AI")
            .setItems(items) { _, which ->
                val sampleKey = keys[which]
                progressBar.visibility = View.VISIBLE
                tvResultStatus.visibility = View.GONE
                lifecycleScope.launch {
                    try {
                        val bmp = OfflineSudokuEngine.generateDemoBoardBitmap(sampleKey)
                        val res = if (isOfflineMode()) {
                            OfflineSudokuEngine.solveBitmap(this@MainActivity, bmp, forcedGridSize = null, includeDebug = true).also {
                                bmp.recycle()
                            }
                        } else {
                            val out = ByteArrayOutputStream()
                            bmp.compress(Bitmap.CompressFormat.JPEG, 92, out)
                            bmp.recycle()
                            ApiClient.solveImage(
                                baseUrl = currentServerUrl(),
                                jpegBytes = out.toByteArray(),
                                model = currentModel(),
                                includeDebug = true,
                                gridSize = null,
                            )
                        }
                        res.onSuccess { data ->
                            lastResponse = data
                            currentOriginalB64 = data.originalImageBase64
                            currentOverlayB64 = data.overlayImageBase64
                            currentWarpedB64 = data.warpedSolvedBase64
                            currentOcrB64 = data.debugSteps["step6_ocr_grid"]
                            viewMode = if (!currentOriginalB64.isNullOrBlank() && data.status == "solved") "compare" else "overlay"
                            toggleViewMode.check(if (viewMode == "compare") R.id.btnViewCompare else R.id.btnViewOverlay)
                            renderResult(data)
                        }.onFailure { err ->
                            tvResultStatus.visibility = View.VISIBLE
                            tvResultStatus.setBackgroundResource(R.drawable.bg_status_err)
                            tvResultStatus.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.status_err))
                            tvResultStatus.text = "Lỗi chạy mẫu: ${err.message}"
                        }
                    } finally {
                        progressBar.visibility = View.GONE
                    }
                }
            }
            .setNegativeButton("Đóng", null)
            .show()
    }

    private fun copySolvedBoardToClipboard() {
        val board = lastResponse?.solvedBoard ?: lastResponse?.detectedBoard
        if (board == null) {
            Toast.makeText(this, "Chưa có ma trận để sao chép.", Toast.LENGTH_SHORT).show()
            return
        }
        val n = board.size
        val width = if (n >= 10) 2 else 1
        val text = board.joinToString("\n") { row ->
            row.joinToString(" ") { v ->
                val s = if (v > 0) v.toString() else "."
                s.padStart(width, ' ')
            }
        }
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("Sudoku ${n}x${n}", text))
        Toast.makeText(this, "Đã sao chép ma trận ${n}×${n} vào bộ nhớ tạm.", Toast.LENGTH_SHORT).show()
    }

    private fun computeMeanConfPercent(data: SolveResponse): String {
        val board = data.detectedBoard ?: return "—"
        val confs = data.confidences ?: return "—"
        var sum = 0.0
        var count = 0
        for (r in board.indices) {
            for (c in board[r].indices) {
                if (board[r][c] > 0 && r < confs.size && c < confs[r].size) {
                    sum += confs[r][c]
                    count++
                }
            }
        }
        if (count == 0) return "—"
        val pct = (sum / count * 100.0).coerceAtMost(99.9)
        return String.format(Locale.US, "%.1f%%", pct)
    }

    private fun renderResult(data: SolveResponse) {
        val n = data.gridSize
        tvResultStatus.visibility = View.VISIBLE
        when (data.status) {
            "solved" -> {
                tvResultStatus.setBackgroundResource(R.drawable.bg_status_ok)
                tvResultStatus.setTextColor(ContextCompat.getColor(this, R.color.status_ok))
                val modePrefix = if (data.isKiller) "Killer Sudoku (${data.killerCagesCount} lồng)" else "bảng ${n}×${n}"
                tvResultStatus.text = "Đã giải $modePrefix bằng ${if (data.modelUsed == "cnn") "AI v8" else "KNN"} (${data.nodesExplored} nút)."
            }
            "killer_unsolvable" -> {
                tvResultStatus.setBackgroundResource(R.drawable.bg_status_warn)
                tvResultStatus.setTextColor(ContextCompat.getColor(this, R.color.status_warn))
                tvResultStatus.text = "Đã nhận diện Killer Sudoku (${data.killerCagesCount} lồng) nhưng chưa khớp tổng 405 — hãy chụp rõ hơn hoặc sửa bảng."
            }
            "invalid_board" -> {
                tvResultStatus.setBackgroundResource(R.drawable.bg_status_warn)
                tvResultStatus.setTextColor(ContextCompat.getColor(this, R.color.status_warn))
                tvResultStatus.text = "Có ${data.conflicts.size} ô trùng số. Bấm 'Sửa ${n}×${n}' để điều chỉnh và giải lại."
            }
            "unsolvable" -> {
                tvResultStatus.setBackgroundResource(R.drawable.bg_status_warn)
                tvResultStatus.setTextColor(ContextCompat.getColor(this, R.color.status_warn))
                tvResultStatus.text = "Bảng hiện vô nghiệm. Bấm 'Sửa ${n}×${n}' để kiểm tra lại các ô nhận dạng."
            }
            else -> {
                tvResultStatus.setBackgroundResource(R.drawable.bg_status_err)
                tvResultStatus.setTextColor(ContextCompat.getColor(this, R.color.status_err))
                tvResultStatus.text = "Không tìm thấy khung bảng Sudoku trong ảnh."
            }
        }

        if (data.detectedBoard != null || currentOverlayB64 != null) {
            cardResult.visibility = View.VISIBLE
            tvMetricGrid.text = if (data.isKiller) "Killer ${n}×${n}" else "${n}×${n}"
            tvMetricSpeed.text = "${data.totalMs.toInt()} ms"
            tvMetricConf.text = computeMeanConfPercent(data)
            btnEditBoard.text = "Sửa ${n}×${n}"
            refreshDisplayedImage()
        } else {
            cardResult.visibility = View.GONE
        }

        if (data.timingBreakdown.isNotEmpty()) {
            cardTimingBreakdown.visibility = View.VISIBLE
            val parts = mutableListOf<String>()
            data.timingBreakdown["board"]?.let { parts.add(String.format(Locale.US, "Tìm bảng & Nắn phẳng : %.0f ms", it)) }
            data.timingBreakdown["ocr"]?.let { parts.add(String.format(Locale.US, "Nhận dạng số AI v8   : %.0f ms", it)) }
            data.timingBreakdown["solve"]?.let { parts.add(String.format(Locale.US, "Giải & MAP Repair    : %.1f ms", it)) }
            data.timingBreakdown["total"]?.let { parts.add(String.format(Locale.US, "Tổng thời gian       : %.0f ms", it)) }
            tvTimingSummary.text = parts.joinToString("\n")
        } else {
            cardTimingBreakdown.visibility = View.GONE
        }

        debugContainer.removeAllViews()
        if (data.debugSteps.isNotEmpty()) {
            cardDebugEmpty.visibility = View.GONE
            val labels = linkedMapOf(
                "step1_clahe" to "Bước 1 — Tiền xử lý & CLAHE (Ch.1–3)",
                "step2_histogram" to "Bước 2 — Biểu đồ Histogram & CDF (Ch.3)",
                "step3_binary" to "Bước 3 — Phân ngưỡng / Bản đồ biên (Ch.2 & 4)",
                "step4_contour_hull" to "Bước 4 — Contour, Convex Hull & 4 góc (Ch.5)",
                "step5_warped" to "Bước 5 — Biến đổi phối cảnh bảng ${n}×${n}",
                "step6_ocr_grid" to "Bước 6 — Nhận dạng ${n * n} ô kèm độ tin cậy",
            )
            labels.forEach { (key, title) ->
                val bmp = decodeBase64Bitmap(data.debugSteps[key]) ?: return@forEach
                debugContainer.addView(createVisualCard(title, bmp))
            }
        } else {
            cardDebugEmpty.visibility = View.VISIBLE
        }
    }

    private fun createVisualCard(title: String, bmp: Bitmap): LinearLayout {
        val density = resources.displayMetrics.density
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundResource(R.drawable.bg_card)
            setPadding((12 * density).toInt(), (10 * density).toInt(), (12 * density).toInt(), (12 * density).toInt())
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = (10 * density).toInt() }

            addView(TextView(this@MainActivity).apply {
                text = title
                setTextColor(ContextCompat.getColor(this@MainActivity, R.color.ink_primary))
                textSize = 12.5f
                setTypeface(null, Typeface.BOLD)
                setPadding(0, 0, 0, (8 * density).toInt())
            })
            addView(ImageView(this@MainActivity).apply {
                setImageBitmap(bmp)
                adjustViewBounds = true
                scaleType = ImageView.ScaleType.FIT_CENTER
                setBackgroundColor(ContextCompat.getColor(this@MainActivity, R.color.bg_surface_subtle))
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    (230 * density).toInt(),
                )
                setOnClickListener { showFullscreenImage(bmp, title) }
            })
        }
    }

    private fun showFullscreenImage(bmp: Bitmap, caption: String) {
        val dlg = Dialog(this, android.R.style.Theme_Black_NoTitleBar_Fullscreen)
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE)
        val density = resources.displayMetrics.density
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#131312"))
            setPadding((14 * density).toInt(), (18 * density).toInt(), (14 * density).toInt(), (14 * density).toInt())
        }
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(TextView(this@MainActivity).apply {
                text = caption
                setTextColor(Color.WHITE)
                textSize = 14f
                setTypeface(null, Typeface.BOLD)
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            })
            addView(TextView(this@MainActivity).apply {
                text = "Đóng"
                setTextColor(Color.parseColor("#93C5FD"))
                textSize = 14f
                setTypeface(null, Typeface.BOLD)
                setPadding((12 * density).toInt(), (6 * density).toInt(), (4 * density).toInt(), (6 * density).toInt())
                setOnClickListener { dlg.dismiss() }
            })
        }
        val iv = ImageView(this).apply {
            setImageBitmap(bmp)
            scaleType = ImageView.ScaleType.FIT_CENTER
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f)
            setOnClickListener { dlg.dismiss() }
        }
        root.addView(header)
        root.addView(iv)
        dlg.setContentView(root)
        dlg.show()
    }

    private fun saveCurrentImageToGallery() {
        val bmp = currentDisplayedBitmap ?: run {
            Toast.makeText(this, "Chưa có ảnh kết quả để lưu.", Toast.LENGTH_SHORT).show()
            return
        }
        try {
            val filename = "SudokuSolved_${System.currentTimeMillis()}.jpg"
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, filename)
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/SudokuSolver")
                }
            }
            val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            if (uri != null) {
                contentResolver.openOutputStream(uri)?.use { out ->
                    bmp.compress(Bitmap.CompressFormat.JPEG, 94, out)
                }
                Toast.makeText(this, "Đã lưu vào Thư viện ($filename).", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(this, "Không tạo được tệp trong Thư viện.", Toast.LENGTH_SHORT).show()
            }
        } catch (e: Exception) {
            Toast.makeText(this, "Lỗi lưu ảnh: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    private fun openBoardEditor() {
        val last = lastResponse ?: return
        val board = last.detectedBoard ?: return
        BoardEditorDialog.show(
            context = this,
            initialBoard = board,
            confidences = last.confidences,
            conflicts = last.conflicts,
            asSystemOverlay = false,
        ) { edited ->
            progressBar.visibility = View.VISIBLE
            lifecycleScope.launch {
                val res = if (isOfflineMode() || last.sessionId == "offline_local") {
                    OfflineSudokuEngine.reSolveOffline(edited)
                } else {
                    ApiClient.reSolve(currentServerUrl(), last.sessionId, edited)
                }
                res.onSuccess { re ->
                    if (re.overlayImageBase64 != null) currentOverlayB64 = re.overlayImageBase64
                    if (re.warpedSolvedBase64 != null) currentWarpedB64 = re.warpedSolvedBase64
                    lastResponse = last.copy(
                        status = re.status,
                        detectedBoard = re.detectedBoard,
                        solvedBoard = re.solvedBoard,
                        conflicts = re.conflicts,
                    )
                    viewMode = "overlay"
                    toggleViewMode.check(R.id.btnViewOverlay)
                    refreshDisplayedImage()
                    tvResultStatus.setBackgroundResource(
                        if (re.status == "solved") R.drawable.bg_status_ok else R.drawable.bg_status_warn,
                    )
                    tvResultStatus.setTextColor(
                        ContextCompat.getColor(
                            this@MainActivity,
                            if (re.status == "solved") R.color.status_ok else R.color.status_warn,
                        ),
                    )
                    tvResultStatus.text = if (re.status == "solved") {
                        "Đã giải lại (${re.solveTimeMs.toInt()} ms) và cập nhật ảnh."
                    } else {
                        "Bảng sau khi sửa vẫn còn lỗi (${re.status})."
                    }
                }.onFailure { err ->
                    Toast.makeText(this@MainActivity, "Lỗi giải lại: ${err.message}", Toast.LENGTH_SHORT).show()
                }
                progressBar.visibility = View.GONE
            }
        }
    }
}
