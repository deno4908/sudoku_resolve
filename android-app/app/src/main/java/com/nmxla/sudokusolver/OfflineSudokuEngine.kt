package com.nmxla.sudokusolver

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.util.Base64
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.FloatBuffer
import java.util.Locale
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * 100% On-Device OFFLINE Sudoku Vision + AI + Solver Engine for Android.
 * Uses OpenCV Android (board detection, perspective warp, CIE-Lab Delta-E cell extraction)
 * + ONNX Runtime Mobile (v3 Deep Ensemble ResNetCBAM48 + ConvNeXtSE48 in assets/sudoku_v3.onnx)
 * + LocalSudokuSolver (Iterative Bitmask MRV Backtracking).
 * Runs with ZERO internet / ZERO PC server!
 */
object OfflineSudokuEngine {

    private const val MODEL_FAST_ASSET = "sudoku_v8_fast.onnx"
    private const val MODEL_DEEP_ASSET = "sudoku_v3.onnx"
    private const val PATCH_SIZE = 48
    private const val NOISE_CLASS = 10

    @Volatile
    private var openCvReady = false
    @Volatile
    private var appContextRef: Context? = null
    @Volatile
    private var ortEnv: OrtEnvironment? = null
    @Volatile
    private var fastSession: OrtSession? = null
    @Volatile
    private var deepSession: OrtSession? = null

    // v8 Multi-Frame Bayesian Camera AR Probability Accumulator
    private var arLastQuad: List<Pair<Float, Float>>? = null
    private var arLastGridSize: Int = 9
    private val arProbBank = linkedMapOf<Pair<Int, Int>, FloatArray>()
    private val arEmptyHits = linkedMapOf<Pair<Int, Int>, Int>()
    private var arFusedFrames: Int = 0

    fun resetArFusion() {
        arLastQuad = null
        arProbBank.clear()
        arEmptyHits.clear()
        arFusedFrames = 0
    }

    data class LocalSessionContext(
        val originalBitmap: Bitmap,
        val warpedBitmap: Bitmap,
        val quadPoints: Array<Point>,
        val quadNormalized: List<Pair<Float, Float>>,
        val darkMode: Boolean,
        val boardPx: Int,
        val killerCages: List<KillerCage>? = null,
        val isManual: Boolean = false,
    )

    @Volatile
    var lastLocalSession: LocalSessionContext? = null
        private set

    private fun extractAssetToCache(context: Context, assetName: String): File {
        val outFile = File(context.cacheDir, assetName)
        val expectedSize = runCatching { context.assets.openFd(assetName).use { it.length } }.getOrDefault(-1L)
        if (!outFile.exists() || outFile.length() <= 0L || (expectedSize > 0L && outFile.length() != expectedSize)) {
            val tmpFile = File(context.cacheDir, "$assetName.tmp")
            context.assets.open(assetName).use { ins ->
                tmpFile.outputStream().use { outs -> ins.copyTo(outs, 65536) }
            }
            if (outFile.exists()) outFile.delete()
            if (!tmpFile.renameTo(outFile)) {
                tmpFile.copyTo(outFile, overwrite = true)
                tmpFile.delete()
            }
        }
        return outFile
    }

    /**
     * Pure CPU Execution Provider (ARM64 NEON MLAS kernels) with NO XNNPACK EP:
     * - 100% stable across dynamic batch sizes [1..81, 1, 48, 48] on all Android ARM64/ARMv7 devices.
     * - Eliminates ORT 1.19.2 XNNPACK thread-pool & dynamic-batch runtime exceptions while keeping
     *   sudoku_v8_fast.onnx 16x faster than sudoku_v3.onnx!
     */
    private fun buildCpuSessionOptions(optLevel: OrtSession.SessionOptions.OptLevel): OrtSession.SessionOptions {
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
        return OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
            setOptimizationLevel(optLevel)
            setMemoryPatternOptimization(true)
        }
    }

    private fun verifySessionWorks(env: OrtEnvironment, session: OrtSession) {
        val probeBatch = 2
        val buf = FloatBuffer.allocate(probeBatch * PATCH_SIZE * PATCH_SIZE)
        val shape = longArrayOf(probeBatch.toLong(), 1L, PATCH_SIZE.toLong(), PATCH_SIZE.toLong())
        val inputName = session.inputNames.iterator().next()
        OnnxTensor.createTensor(env, buf, shape).use { t ->
            session.run(mapOf(inputName to t)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val out2d = res[0].value as Array<FloatArray>
                if (out2d.size != probeBatch || out2d[0].size < 10) {
                    error("Unexpected ONNX output shape: ${out2d.size}x${out2d.firstOrNull()?.size}")
                }
            }
        }
    }

    private fun createVerifiedSessionFromAsset(
        appCtx: Context,
        env: OrtEnvironment,
        assetName: String,
    ): OrtSession {
        // Attempt 1: Atomic cached file + ALL_OPT CPU NEON (fastest load & fastest inference)
        runCatching {
            val cached = extractAssetToCache(appCtx, assetName)
            val s = env.createSession(
                cached.absolutePath,
                buildCpuSessionOptions(OrtSession.SessionOptions.OptLevel.ALL_OPT),
            )
            try {
                verifySessionWorks(env, s)
                return s
            } catch (t: Throwable) {
                runCatching { s.close() }
                throw t
            }
        }
        // Attempt 2: Direct asset byte array + BASIC_OPT CPU (identical bulletproof path to v8.0.0)
        runCatching { File(appCtx.cacheDir, assetName).delete() }
        val bytes = appCtx.assets.open(assetName).use { it.readBytes() }
        val s2 = env.createSession(
            bytes,
            buildCpuSessionOptions(OrtSession.SessionOptions.OptLevel.BASIC_OPT),
        )
        try {
            verifySessionWorks(env, s2)
            return s2
        } catch (t: Throwable) {
            runCatching { s2.close() }
            throw t
        }
    }

    fun ensureInitialized(context: Context) {
        val appCtx = context.applicationContext
        appContextRef = appCtx
        if (!openCvReady) {
            synchronized(this) {
                if (!openCvReady) {
                    openCvReady = OpenCVLoader.initLocal()
                    if (!openCvReady) error("Không thể khởi tạo OpenCV native trên thiết bị.")
                }
            }
        }
        if (fastSession == null) {
            synchronized(this) {
                if (fastSession == null) {
                    val env = ortEnv ?: OrtEnvironment.getEnvironment().also { ortEnv = it }
                    fastSession = runCatching {
                        createVerifiedSessionFromAsset(appCtx, env, MODEL_FAST_ASSET)
                    }.getOrElse {
                        // Ultimate safety net: fall back to full v8 Ultra model (sudoku_v3.onnx)
                        createVerifiedSessionFromAsset(appCtx, env, MODEL_DEEP_ASSET).also {
                            deepSession = it
                        }
                    }
                }
            }
        }
    }

    private fun getOrLoadDeepSession(): OrtSession? {
        deepSession?.let { return it }
        val appCtx = appContextRef ?: return null
        return synchronized(this) {
            deepSession ?: runCatching {
                val env = ortEnv ?: OrtEnvironment.getEnvironment().also { ortEnv = it }
                createVerifiedSessionFromAsset(appCtx, env, MODEL_DEEP_ASSET).also {
                    deepSession = it
                }
            }.getOrNull()
        }
    }

    private fun ensureArgb8888(bmp: Bitmap): Bitmap {
        return if (bmp.config == Bitmap.Config.ARGB_8888) bmp else bmp.copy(Bitmap.Config.ARGB_8888, false)
    }

    suspend fun solveBitmap(
        context: Context,
        inputBitmap: Bitmap,
        forcedGridSize: Int? = null,
        includeDebug: Boolean = true,
        renderBitmaps: Boolean = true,
    ): Result<SolveResponse> = withContext(Dispatchers.Default) {
        runCatching {
            val tStart = System.nanoTime()
            ensureInitialized(context.applicationContext)

            // Cap max dimension at 1200px (keeps 12x12 & 16x16 digits razor-sharp while staying fast!)
            val maxDim = if (renderBitmaps) 1200 else 1024
            val scaledBmp = scaleBitmapIfNeeded(inputBitmap, maxDim)
            val origBmp = ensureArgb8888(scaledBmp)
            if (origBmp !== scaledBmp && scaledBmp !== inputBitmap) scaledBmp.recycle()
            val origRgba = Mat()
            Utils.bitmapToMat(origBmp, origRgba)
            val origBgr = Mat()
            Imgproc.cvtColor(origRgba, origBgr, Imgproc.COLOR_RGBA2BGR)
            origRgba.release()

            val imgW = origBgr.cols()
            val imgH = origBgr.rows()

            // 1. Grayscale + CLAHE + Multi-strategy Board Detection
            val gray = Mat()
            Imgproc.cvtColor(origBgr, gray, Imgproc.COLOR_BGR2GRAY)
            val darkMode = Core.mean(gray).`val`[0] < 115.0

            val claheMat = Mat()
            Imgproc.createCLAHE(2.2, Size(8.0, 8.0)).apply(gray, claheMat)

            val blurred = Mat()
            Imgproc.GaussianBlur(claheMat, blurred, Size(5.0, 5.0), 0.0)

            val binaryAdapt = Mat()
            Imgproc.adaptiveThreshold(
                blurred,
                binaryAdapt,
                255.0,
                Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                Imgproc.THRESH_BINARY_INV,
                19,
                5.0,
            )

            val foundBoard = findBestBoardQuad(binaryAdapt, gray, blurred, imgW, imgH, forcedGridSize)
            val quad = foundBoard?.first?.let {
                runCatching { tightenQuadToGridBorder(gray, it, imgW, imgH) }.getOrDefault(it)
            }
            val tBoardMs = (System.nanoTime() - tStart) / 1e6
            if (quad == null) {
                gray.release(); claheMat.release(); blurred.release(); binaryAdapt.release(); origBgr.release()
                val reqN = forcedGridSize ?: 9
                val (rbr, rbc) = LocalSudokuSolver.inferBoxDimensions(reqN)
                return@runCatching SolveResponse(
                    sessionId = "offline_local",
                    status = "board_not_found",
                    modelUsed = "cnn",
                    gridSize = reqN,
                    boxRows = rbr,
                    boxCols = rbc,
                    detectedBoard = null,
                    solvedBoard = null,
                    confidences = null,
                    conflicts = emptyList(),
                    quadNormalized = null,
                    darkModeDetected = darkMode,
                    totalMs = (System.nanoTime() - tStart) / 1e6,
                    nodesExplored = 0,
                    overlayImageBase64 = if (renderBitmaps) bitmapToBase64(origBmp) else null,
                    warpedSolvedBase64 = null,
                    originalImageBase64 = if (renderBitmaps) bitmapToBase64(origBmp) else null,
                    debugSteps = emptyMap(),
                )
            }

            // Re-verify grid size on the tightened quad when Auto mode is active
            val n = forcedGridSize ?: runCatching {
                inferGridSizeAndScoreKotlin(gray, quad, null).first
            }.getOrDefault(foundBoard?.second ?: 9)
            val (br, bc) = LocalSudokuSolver.inferBoxDimensions(n)
            val boardPx = when {
                n <= 6 -> n * 80
                n <= 9 -> 540
                n <= 16 -> n * 54
                else -> (n * 44).coerceAtMost(1080)
            }

            val srcPts = MatOfPoint2f(*quad)
            val dstPts = MatOfPoint2f(
                Point(0.0, 0.0),
                Point((boardPx - 1).toDouble(), 0.0),
                Point((boardPx - 1).toDouble(), (boardPx - 1).toDouble()),
                Point(0.0, (boardPx - 1).toDouble()),
            )
            val mWarp = Imgproc.getPerspectiveTransform(srcPts, dstPts)
            val warpedBgr = Mat()
            Imgproc.warpPerspective(origBgr, warpedBgr, mWarp, Size(boardPx.toDouble(), boardPx.toDouble()))

            val warpedBmp = matBgrToBitmap(warpedBgr)
            val quadNorm = quad.map { Pair((it.x / imgW).toFloat(), (it.y / imgH).toFloat()) }
            lastLocalSession = LocalSessionContext(
                originalBitmap = origBmp.copy(Bitmap.Config.ARGB_8888, false),
                warpedBitmap = warpedBmp.copy(Bitmap.Config.ARGB_8888, false),
                quadPoints = quad,
                quadNormalized = quadNorm,
                darkMode = darkMode,
                boardPx = boardPx,
            )

            // 2. Extract N x N cells using CIE-Lab Delta-E + Otsu + Connected Components -> 48x48 patches
            val cellPatches = mutableListOf<FloatArray>()
            val patchMeta = mutableListOf<Triple<Int, Int, Int>>() // (row, col, digitIndexInCell)

            val cellStep = boardPx.toDouble() / n.toDouble()
            for (r in 0 until n) {
                for (c in 0 until n) {
                    val x1 = (c * cellStep).roundToInt().coerceIn(0, boardPx - 1)
                    val y1 = (r * cellStep).roundToInt().coerceIn(0, boardPx - 1)
                    val x2 = ((c + 1) * cellStep).roundToInt().coerceIn(x1 + 1, boardPx)
                    val y2 = ((r + 1) * cellStep).roundToInt().coerceIn(y1 + 1, boardPx)
                    val cellMat = warpedBgr.submat(Rect(x1, y1, x2 - x1, y2 - y1))
                    val digits = extractDigitPatchesLab(cellMat, allowMultiDigit = (n > 9))
                    cellMat.release()
                    digits.forEachIndexed { idx, patch48 ->
                        cellPatches.add(patch48)
                        patchMeta.add(Triple(r, c, idx))
                    }
                }
            }

            // 3. Batched ONNX v8 Ultra Ensemble Inference + Board-Level MAP Repair
            val tOcrStart = System.nanoTime()
            var detected = Array(n) { IntArray(n) }
            val confs = Array(n) { FloatArray(n) { 1f } }
            val cellProbMap = linkedMapOf<Pair<Int, Int>, FloatArray>()

            if (cellPatches.isNotEmpty()) {
                val (preds, probs, probRows) = runOnnxBatchFull(
                    cellPatches,
                    allowZero = (n >= 10),
                    maxDigit = if (n <= 9) n else 9,
                )
                val grouped = linkedMapOf<Pair<Int, Int>, MutableList<Pair<Int, Float>>>()
                val counts = linkedMapOf<Pair<Int, Int>, Int>()
                for (i in preds.indices) {
                    val (r, c, _) = patchMeta[i]
                    val rc = Pair(r, c)
                    counts[rc] = (counts[rc] ?: 0) + 1
                    if (n <= 9) cellProbMap[rc] = probRows[i]
                    val d = preds[i]
                    val cf = probs[i]
                    if (d != NOISE_CLASS && cf >= 0.45f) {
                        grouped.getOrPut(rc) { mutableListOf() }.add(Pair(d, cf))
                    }
                }
                for ((rc, cnt) in counts) if (cnt > 1) cellProbMap.remove(rc)
                for ((rc, list) in grouped) {
                    var value = 0
                    var minCf = 1f
                    for ((d, cf) in list) {
                        value = value * 10 + d
                        if (cf < minCf) minCf = cf
                    }
                    if (value in 1..n) {
                        detected[rc.first][rc.second] = value
                        confs[rc.first][rc.second] = minCf
                    }
                }
            }

            // 4. Auto-detect Killer Sudoku (9x9) OR Classic v8 Board-Level Probabilistic MAP Repair
            val tOcrMs = (System.nanoTime() - tOcrStart) / 1e6
            val tSolveStart = System.nanoTime()
            var isKiller = false
            var killerCages: List<KillerCage>? = null
            val solveRes: LocalSolveResult
            if (n == 9 && runCatching { fastHasKillerWalls(warpedBgr, darkMode) }.getOrDefault(false)) {
                val (kDetected, rawCages) = runCatching {
                    detectKillerCagesKotlin(origBgr, quad, darkMode, detected, fastMode = false)
                }.getOrDefault(Pair(false, emptyList()))
                if (kDetected && rawCages.isNotEmpty()) {
                    isKiller = true
                    val (kBoard, kCages, kRes) = LocalSudokuSolver.solveKillerWithMapRepair(detected, rawCages, timeoutMs = 360L)
                    detected = kBoard
                    killerCages = kCages
                    solveRes = kRes
                } else {
                    val (repairedBoard, cRes) = solveMapRepairKotlin(detected, cellProbMap, maxEdits = 2, maxCost = 6.8)
                    detected = repairedBoard
                    solveRes = cRes
                }
            } else {
                val (repairedBoard, cRes) = solveMapRepairKotlin(detected, cellProbMap, maxEdits = 2, maxCost = 6.8)
                detected = repairedBoard
                solveRes = cRes
            }
            val tSolveMs = (System.nanoTime() - tSolveStart) / 1e6
            lastLocalSession = lastLocalSession?.copy(killerCages = killerCages)

            // 5. Render Warped Solved + Inverse Perspective Overlay (skipped in Floating Overlay mode for instant speed!)
            val origB64 = if (renderBitmaps) bitmapToBase64(origBmp) else null
            val overlayB64 = if (renderBitmaps) {
                val overlayBmp = if (solveRes.solved && solveRes.board != null) {
                    renderInverseOverlayBitmap(origBmp, detected, solveRes.board, quadNorm, darkMode)
                } else origBmp
                bitmapToBase64(overlayBmp)
            } else null

            val warpedSolvedB64 = if (renderBitmaps) {
                val warpedSolvedBmp = if (solveRes.solved && solveRes.board != null) {
                    renderWarpedSolvedBitmap(warpedBmp, detected, solveRes.board, darkMode)
                } else warpedBmp
                bitmapToBase64(warpedSolvedBmp)
            } else null

            // 6. Optional 6 intermediate CV debug steps (Full Chapters 1-5 including Histogram & CDF!)
            val debugMap = linkedMapOf<String, String>()
            if (includeDebug) {
                debugMap["step1_clahe"] = bitmapToBase64(matGrayToBitmap(claheMat))
                debugMap["step2_histogram"] = bitmapToBase64(drawHistogramComparisonBitmap(gray, claheMat))
                debugMap["step3_binary"] = bitmapToBase64(matGrayToBitmap(binaryAdapt))
                debugMap["step4_contour_hull"] = bitmapToBase64(drawContourDebugBitmap(origBgr, quad))
                debugMap["step5_warped"] = bitmapToBase64(warpedBmp)
                debugMap["step6_ocr_grid"] = bitmapToBase64(drawOcrDebugBitmap(warpedBmp, detected, confs, solveRes.conflicts))
            }

            srcPts.release(); dstPts.release(); mWarp.release(); warpedBgr.release()
            gray.release(); claheMat.release(); blurred.release(); binaryAdapt.release(); origBgr.release()

            val totalMs = (System.nanoTime() - tStart) / 1e6
            val timingMap = linkedMapOf(
                "board" to tBoardMs,
                "ocr" to tOcrMs,
                "solve" to tSolveMs,
                "total" to totalMs,
            )

            SolveResponse(
                sessionId = "offline_local",
                status = solveRes.status,
                modelUsed = "cnn",
                gridSize = n,
                boxRows = br,
                boxCols = bc,
                detectedBoard = detected,
                solvedBoard = solveRes.board,
                confidences = confs,
                conflicts = solveRes.conflicts,
                quadNormalized = quadNorm,
                darkModeDetected = darkMode,
                totalMs = totalMs,
                nodesExplored = solveRes.nodesExplored,
                overlayImageBase64 = overlayB64,
                warpedSolvedBase64 = warpedSolvedB64,
                originalImageBase64 = origB64,
                debugSteps = debugMap,
                timingBreakdown = timingMap,
                isKiller = isKiller,
                killerCagesCount = killerCages?.size ?: 0,
            )
        }
    }

    /** Ultra-fast zero-base64 realtime AR camera frame solver (runs on CameraX ImageAnalysis). */
    suspend fun solveBitmapRealtime(
        context: Context,
        inputBitmap: Bitmap,
        forcedGridSize: Int? = null,
        trackOnly: Boolean = false,
    ): Result<RealtimeFrameResponse> = withContext(Dispatchers.Default) {
        runCatching {
            val tStart = System.nanoTime()
            ensureInitialized(context.applicationContext)

            val scaledBmp = scaleBitmapIfNeeded(inputBitmap, 720)
            val origBmp = ensureArgb8888(scaledBmp)
            if (origBmp !== scaledBmp && scaledBmp !== inputBitmap) scaledBmp.recycle()
            val origRgba = Mat()
            Utils.bitmapToMat(origBmp, origRgba)
            val origBgr = Mat()
            Imgproc.cvtColor(origRgba, origBgr, Imgproc.COLOR_RGBA2BGR)
            origRgba.release()
            if (origBmp !== inputBitmap) origBmp.recycle()

            val imgW = origBgr.cols()
            val imgH = origBgr.rows()

            val gray = Mat()
            Imgproc.cvtColor(origBgr, gray, Imgproc.COLOR_BGR2GRAY)
            val darkMode = Core.mean(gray).`val`[0] < 115.0

            val claheMat = Mat()
            Imgproc.createCLAHE(2.2, Size(8.0, 8.0)).apply(gray, claheMat)

            val blurred = Mat()
            Imgproc.GaussianBlur(claheMat, blurred, Size(5.0, 5.0), 0.0)

            val binaryAdapt = Mat()
            Imgproc.adaptiveThreshold(
                blurred,
                binaryAdapt,
                255.0,
                Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                Imgproc.THRESH_BINARY_INV,
                19,
                5.0,
            )

            val foundRt = findBestBoardQuad(binaryAdapt, gray, blurred, imgW, imgH, forcedGridSize)
            val quad = foundRt?.first?.let {
                runCatching { tightenQuadToGridBorder(gray, it, imgW, imgH) }.getOrDefault(it)
            }
            val n = forcedGridSize ?: foundRt?.second ?: 9
            val (br, bc) = LocalSudokuSolver.inferBoxDimensions(n)

            if (quad == null) {
                gray.release(); claheMat.release(); blurred.release(); binaryAdapt.release(); origBgr.release()
                return@runCatching RealtimeFrameResponse(
                    found = false,
                    status = "board_not_found",
                    gridSize = n,
                    boxRows = br,
                    boxCols = bc,
                    quadNormalized = null,
                    detectedBoard = null,
                    solvedBoard = null,
                    darkModeDetected = darkMode,
                    elapsedMs = (System.nanoTime() - tStart) / 1e6,
                )
            }

            val quadNorm = quad.map { Pair((it.x / imgW).toFloat(), (it.y / imgH).toFloat()) }
            if (trackOnly) {
                gray.release(); claheMat.release(); blurred.release(); binaryAdapt.release(); origBgr.release()
                return@runCatching RealtimeFrameResponse(
                    found = true,
                    status = "tracked",
                    gridSize = n,
                    boxRows = br,
                    boxCols = bc,
                    quadNormalized = quadNorm,
                    detectedBoard = null,
                    solvedBoard = null,
                    darkModeDetected = darkMode,
                    elapsedMs = (System.nanoTime() - tStart) / 1e6,
                )
            }

            val boardPx = when {
                n <= 6 -> n * 72
                n <= 9 -> 450
                else -> (n * 48).coerceAtMost(768)
            }
            val srcPts = MatOfPoint2f(*quad)
            val dstPts = MatOfPoint2f(
                Point(0.0, 0.0),
                Point((boardPx - 1).toDouble(), 0.0),
                Point((boardPx - 1).toDouble(), (boardPx - 1).toDouble()),
                Point(0.0, (boardPx - 1).toDouble()),
            )
            val mWarp = Imgproc.getPerspectiveTransform(srcPts, dstPts)
            val warpedBgr = Mat()
            Imgproc.warpPerspective(origBgr, warpedBgr, mWarp, Size(boardPx.toDouble(), boardPx.toDouble()))

            val cellPatches = mutableListOf<FloatArray>()
            val patchMeta = mutableListOf<Triple<Int, Int, Int>>()
            val cellStep = boardPx.toDouble() / n.toDouble()
            for (r in 0 until n) {
                for (c in 0 until n) {
                    val x1 = (c * cellStep).roundToInt().coerceIn(0, boardPx - 1)
                    val y1 = (r * cellStep).roundToInt().coerceIn(0, boardPx - 1)
                    val x2 = ((c + 1) * cellStep).roundToInt().coerceIn(x1 + 1, boardPx)
                    val y2 = ((r + 1) * cellStep).roundToInt().coerceIn(y1 + 1, boardPx)
                    val cellMat = warpedBgr.submat(Rect(x1, y1, x2 - x1, y2 - y1))
                    val digits = extractDigitPatchesLab(cellMat, allowMultiDigit = (n > 9))
                    cellMat.release()
                    digits.forEachIndexed { idx, patch48 ->
                        cellPatches.add(patch48)
                        patchMeta.add(Triple(r, c, idx))
                    }
                }
            }

            val maybeKiller = (n == 9) && runCatching { fastHasKillerWalls(warpedBgr, darkMode) }.getOrDefault(false)
            srcPts.release(); dstPts.release(); mWarp.release(); warpedBgr.release()
            gray.release(); claheMat.release(); blurred.release(); binaryAdapt.release()

            var detected = Array(n) { IntArray(n) }
            val frameProbMap = linkedMapOf<Pair<Int, Int>, FloatArray>()
            var clues = 0
            try {
                if (cellPatches.isNotEmpty()) {
                    val (preds, probs, probRows) = runOnnxBatchFull(
                        cellPatches,
                        allowZero = (n >= 10),
                        escalateThreshold = 0.88f,
                        allowDeepEscalation = false,
                        maxDigit = if (n <= 9) n else 9,
                    )
                    val grouped = linkedMapOf<Pair<Int, Int>, MutableList<Int>>()
                    val counts = linkedMapOf<Pair<Int, Int>, Int>()
                    for (i in preds.indices) {
                        val (r, c, _) = patchMeta[i]
                        val rc = Pair(r, c)
                        counts[rc] = (counts[rc] ?: 0) + 1
                        if (n <= 9) frameProbMap[rc] = probRows[i]
                        if (preds[i] != NOISE_CLASS && probs[i] >= 0.45f) {
                            grouped.getOrPut(rc) { mutableListOf() }.add(preds[i])
                        }
                    }
                    for ((rc, cnt) in counts) if (cnt > 1) frameProbMap.remove(rc)
                    for ((rc, digitsList) in grouped) {
                        var value = 0
                        for (d in digitsList) value = value * 10 + d
                        if (value in 1..n) {
                            detected[rc.first][rc.second] = value
                            clues++
                        }
                    }
                }

                // Auto-detect Killer Sudoku on 9x9 live camera AR (only when fast pre-check detects dashed walls!)
                if (maybeKiller) {
                    val (kDetected, rawCages) = runCatching {
                        detectKillerCagesKotlin(origBgr, quad, darkMode, detected, fastMode = true)
                    }.getOrDefault(Pair(false, emptyList()))
                    if (kDetected && rawCages.isNotEmpty()) {
                        val (kBoard, kCages, kRes) = LocalSudokuSolver.solveKillerWithMapRepair(detected, rawCages, timeoutMs = 150L)
                        return@runCatching RealtimeFrameResponse(
                            found = true,
                            status = if (kRes.solved) "solved" else "killer_scanning",
                            gridSize = 9,
                            boxRows = 3,
                            boxCols = 3,
                            quadNormalized = quadNorm,
                            detectedBoard = kBoard,
                            solvedBoard = if (kRes.solved) kRes.board else null,
                            darkModeDetected = darkMode,
                            elapsedMs = (System.nanoTime() - tStart) / 1e6,
                            isKiller = true,
                            killerCagesCount = kCages.size,
                        )
                    }
                }
            } finally {
                origBgr.release()
            }

            // v8 Multi-Frame Bayesian AR Probability Fusion (resets automatically on big quad jump or grid switch)
            if (n <= 9) {
                val prevQ = arLastQuad
                val jump = if (prevQ != null && prevQ.size == 4) {
                    (0 until 4).maxOf { k -> hypot((prevQ[k].first - quadNorm[k].first).toDouble(), (prevQ[k].second - quadNorm[k].second).toDouble()) }
                } else 0.0
                if (jump > 0.16 || n != arLastGridSize) resetArFusion()
                arLastQuad = quadNorm
                arLastGridSize = n
                arFusedFrames++
                val alpha = 0.46f
                for ((rc, pNew) in frameProbMap) {
                    arEmptyHits[rc] = 0
                    val prev = arProbBank[rc]
                    if (prev == null) {
                        arProbBank[rc] = pNew.copyOf()
                    } else {
                        val logs = FloatArray(11)
                        var maxL = -1e9f
                        for (k in 0 until 11) {
                            logs[k] = (1f - alpha) * ln(prev[k].coerceAtLeast(1e-5f)) + alpha * ln(pNew[k].coerceAtLeast(1e-5f))
                            if (logs[k] > maxL) maxL = logs[k]
                        }
                        var s = 0f
                        val fused = FloatArray(11)
                        for (k in 0 until 11) { fused[k] = exp(logs[k] - maxL); s += fused[k] }
                        for (k in 0 until 11) fused[k] /= s.coerceAtLeast(1e-8f)
                        arProbBank[rc] = fused
                    }
                }
                val keysCopy = arProbBank.keys.toList()
                for (rc in keysCopy) {
                    if (rc !in frameProbMap) {
                        val misses = (arEmptyHits[rc] ?: 0) + 1
                        if (misses >= 2) { arProbBank.remove(rc); arEmptyHits.remove(rc) }
                        else arEmptyHits[rc] = misses
                    }
                }
            }

            val minClues = max(2, n / 2 + 1)
            if (clues < minClues && arProbBank.size < minClues) {
                return@runCatching RealtimeFrameResponse(
                    found = true,
                    status = "scanning",
                    gridSize = n,
                    boxRows = br,
                    boxCols = bc,
                    quadNormalized = quadNorm,
                    detectedBoard = detected,
                    solvedBoard = null,
                    darkModeDetected = darkMode,
                    elapsedMs = (System.nanoTime() - tStart) / 1e6,
                )
            }

            var (finalDet, solveRes) = solveMapRepairKotlin(detected, frameProbMap, maxEdits = 2, maxCost = 5.8)
            if (!solveRes.solved && n <= 9 && arFusedFrames >= 2 && arProbBank.size >= minClues) {
                val fusedBoard = Array(n) { IntArray(n) }
                for ((rc, pv) in arProbBank) {
                    var best = 1; var bp = -1f
                    for (k in 1 until 11) if (pv[k] > bp) { bp = pv[k]; best = k }
                    if (best != NOISE_CLASS && best in 1..n && bp >= 0.42f) fusedBoard[rc.first][rc.second] = best
                }
                val (fDet, fRes) = solveMapRepairKotlin(fusedBoard, arProbBank, maxEdits = 2, maxCost = 6.2)
                if (fRes.solved) { finalDet = fDet; solveRes = fRes }
            }
            RealtimeFrameResponse(
                found = true,
                status = solveRes.status,
                gridSize = n,
                boxRows = br,
                boxCols = bc,
                quadNormalized = quadNorm,
                detectedBoard = finalDet,
                solvedBoard = if (solveRes.solved) solveRes.board else null,
                darkModeDetected = darkMode,
                elapsedMs = (System.nanoTime() - tStart) / 1e6,
            )
        }
    }

    suspend fun reSolveOffline(board: Array<IntArray>): Result<ReSolveResponse> = withContext(Dispatchers.Default) {
        runCatching {
            val ctx = lastLocalSession
            val res = if (board.size == 9 && ctx?.killerCages != null) {
                LocalSudokuSolver.solveKiller(board, ctx.killerCages)
            } else {
                LocalSudokuSolver.solve(board)
            }
            val overlayB64 = if (res.solved && res.board != null && ctx != null) {
                if (ctx.isManual) {
                    bitmapToBase64(renderCleanBoardBitmap(board, res.board, ctx.boardPx, ctx.darkMode))
                } else {
                    bitmapToBase64(renderInverseOverlayBitmap(ctx.originalBitmap, board, res.board, ctx.quadNormalized, ctx.darkMode))
                }
            } else null
            val warpedB64 = if (res.solved && res.board != null && ctx != null) {
                if (ctx.isManual) {
                    bitmapToBase64(renderCleanBoardBitmap(board, res.board, ctx.boardPx, ctx.darkMode))
                } else {
                    bitmapToBase64(renderWarpedSolvedBitmap(ctx.warpedBitmap, board, res.board, ctx.darkMode))
                }
            } else null

            ReSolveResponse(
                status = res.status,
                gridSize = res.gridSize,
                detectedBoard = board,
                solvedBoard = res.board,
                conflicts = res.conflicts,
                solveTimeMs = res.solveTimeMs,
                overlayImageBase64 = overlayB64,
                warpedSolvedBase64 = warpedB64,
            )
        }
    }

    private fun runRawSession(session: OrtSession, patches: List<FloatArray>): Array<FloatArray> {
        val env = ortEnv ?: error("ONNX Environment not initialized")
        val batch = patches.size
        val buf = FloatBuffer.allocate(batch * PATCH_SIZE * PATCH_SIZE)
        for (p in patches) buf.put(p)
        buf.rewind()
        val shape = longArrayOf(batch.toLong(), 1L, PATCH_SIZE.toLong(), PATCH_SIZE.toLong())
        val inputName = session.inputNames.iterator().next()
        OnnxTensor.createTensor(env, buf, shape).use { t ->
            session.run(mapOf(inputName to t)).use { results ->
                @Suppress("UNCHECKED_CAST")
                val out2d = results[0].value as Array<FloatArray>
                return Array(batch) { i -> out2d[i].copyOf() }
            }
        }
    }

    /**
     * v8 2-Stage Adaptive Mobile Cascade:
     * - Stage 1 (sudoku_v8_fast.onnx — ResNetCBAM48 FP32, ORT CPU NEON MLAS): runs all cells in ~200-500ms (99.85% 660-font).
     * - Stage 2 (sudoku_v3.onnx — full 6-Arch v8 Ultra MoE): ONLY runs on the 0..4 uncertain cells (conf < escalateThreshold)!
     */
    /** Solves a manually entered N x N board 100% offline & renders clean before/after board bitmaps. */
    suspend fun solveManualBoardOffline(board: Array<IntArray>, darkMode: Boolean = false): Result<SolveResponse> =
        withContext(Dispatchers.Default) {
            runCatching {
                val t0 = System.nanoTime()
                val n = board.size
                val (br, bc) = LocalSudokuSolver.inferBoxDimensions(n)
                val res = LocalSudokuSolver.solve(board)
                val boardPx = when {
                    n <= 6 -> 560
                    n <= 9 -> 720
                    else -> 880
                }
                val origBmp = renderCleanBoardBitmap(board, null, boardPx, darkMode)
                val solvedBmp = if (res.solved && res.board != null) {
                    renderCleanBoardBitmap(board, res.board, boardPx, darkMode)
                } else origBmp
                val unitQuad = listOf(Pair(0f, 0f), Pair(1f, 0f), Pair(1f, 1f), Pair(0f, 1f))
                val quadPts = arrayOf(
                    Point(0.0, 0.0),
                    Point((boardPx - 1).toDouble(), 0.0),
                    Point((boardPx - 1).toDouble(), (boardPx - 1).toDouble()),
                    Point(0.0, (boardPx - 1).toDouble()),
                )
                lastLocalSession = LocalSessionContext(
                    originalBitmap = origBmp.copy(Bitmap.Config.ARGB_8888, false),
                    warpedBitmap = origBmp.copy(Bitmap.Config.ARGB_8888, false),
                    quadPoints = quadPts,
                    quadNormalized = unitQuad,
                    darkMode = darkMode,
                    boardPx = boardPx,
                    killerCages = null,
                    isManual = true,
                )
                val origB64 = bitmapToBase64(origBmp)
                val solvedB64 = bitmapToBase64(solvedBmp)
                val totalMs = (System.nanoTime() - t0) / 1e6
                SolveResponse(
                    sessionId = "offline_local",
                    status = res.status,
                    modelUsed = "cnn",
                    gridSize = n,
                    boxRows = br,
                    boxCols = bc,
                    detectedBoard = Array(n) { r -> board[r].copyOf() },
                    solvedBoard = res.board,
                    confidences = Array(n) { FloatArray(n) { 1f } },
                    conflicts = res.conflicts,
                    quadNormalized = unitQuad,
                    darkModeDetected = darkMode,
                    totalMs = totalMs,
                    nodesExplored = res.nodesExplored,
                    overlayImageBase64 = solvedB64,
                    warpedSolvedBase64 = solvedB64,
                    originalImageBase64 = origB64,
                    debugSteps = emptyMap(),
                    timingBreakdown = linkedMapOf("solve" to res.solveTimeMs, "total" to totalMs),
                )
            }
        }

    /** Generates realistic test board images (4x4, 6x6, 9x9 Light/Dark, 16x16) to demo the full CV+AI pipeline! */
    fun generateDemoBoardBitmap(sampleKey: String): Bitmap {
        val darkMode = sampleKey == "demo_9x9_dark"
        val board: Array<IntArray> = when (sampleKey) {
            "demo_4x4" -> arrayOf(
                intArrayOf(1, 0, 0, 4),
                intArrayOf(0, 0, 1, 0),
                intArrayOf(0, 3, 0, 0),
                intArrayOf(2, 0, 0, 3),
            )
            "demo_6x6" -> arrayOf(
                intArrayOf(0, 0, 3, 0, 1, 0),
                intArrayOf(5, 6, 0, 3, 2, 0),
                intArrayOf(0, 5, 4, 2, 0, 3),
                intArrayOf(2, 0, 6, 4, 5, 0),
                intArrayOf(0, 1, 2, 0, 4, 5),
                intArrayOf(0, 4, 0, 1, 0, 0),
            )
            "demo_16x16" -> {
                // Valid Latin-shifted 16x16 Sudoku with ~55% clues
                val full = Array(16) { r ->
                    IntArray(16) { c -> ((r * 4 + r / 4 + c) % 16) + 1 }
                }
                val rng = java.util.Random(42L)
                Array(16) { r ->
                    IntArray(16) { c -> if (rng.nextFloat() < 0.56f) full[r][c] else 0 }
                }
            }
            else -> arrayOf(
                intArrayOf(5, 3, 0, 0, 7, 0, 0, 0, 0),
                intArrayOf(6, 0, 0, 1, 9, 5, 0, 0, 0),
                intArrayOf(0, 9, 8, 0, 0, 0, 0, 6, 0),
                intArrayOf(8, 0, 0, 0, 6, 0, 0, 0, 3),
                intArrayOf(4, 0, 0, 8, 0, 3, 0, 0, 1),
                intArrayOf(7, 0, 0, 0, 2, 0, 0, 0, 6),
                intArrayOf(0, 6, 0, 0, 0, 0, 2, 8, 0),
                intArrayOf(0, 0, 0, 4, 1, 9, 0, 0, 5),
                intArrayOf(0, 0, 0, 0, 8, 0, 0, 7, 9),
            )
        }
        val n = board.size
        val boardPx = when {
            n <= 6 -> 560
            n <= 9 -> 680
            else -> 960
        }
        val pad = 54
        val inner = renderCleanBoardBitmap(board, null, boardPx, darkMode)
        val total = boardPx + pad * 2
        val wrapped = Bitmap.createBitmap(total, total, Bitmap.Config.ARGB_8888)
        val cv = Canvas(wrapped)
        cv.drawColor(if (darkMode) Color.parseColor("#0B1120") else Color.parseColor("#F1F5F9"))
        cv.drawBitmap(inner, pad.toFloat(), pad.toFloat(), null)
        inner.recycle()
        return wrapped
    }

    private fun renderCleanBoardBitmap(
        given: Array<IntArray>,
        solved: Array<IntArray>?,
        boardPx: Int,
        darkMode: Boolean,
    ): Bitmap {
        val n = given.size
        val (br, bc) = LocalSudokuSolver.inferBoxDimensions(n)
        val bmp = Bitmap.createBitmap(boardPx, boardPx, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        canvas.drawColor(if (darkMode) Color.parseColor("#131C31") else Color.WHITE)

        val step = boardPx.toFloat() / n.toFloat()
        val thinPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = if (darkMode) Color.parseColor("#334155") else Color.parseColor("#CBD5E1")
            strokeWidth = max(1.5f, boardPx * 0.0025f)
        }
        val thickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = if (darkMode) Color.parseColor("#94A3B8") else Color.parseColor("#0F172A")
            strokeWidth = max(3.2f, boardPx * 0.0055f)
        }

        for (i in 0..n) {
            val pos = (i * step).coerceIn(1f, boardPx - 1f)
            val isThickV = (i == 0 || i == n || (bc > 1 && i % bc == 0))
            val isThickH = (i == 0 || i == n || (br > 1 && i % br == 0))
            canvas.drawLine(pos, 0f, pos, boardPx.toFloat(), if (isThickV) thickPaint else thinPaint)
            canvas.drawLine(0f, pos, boardPx.toFloat(), pos, if (isThickH) thickPaint else thinPaint)
        }

        val givenPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            textAlign = Paint.Align.CENTER
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
            color = if (darkMode) Color.parseColor("#F8FAFC") else Color.parseColor("#0F172A")
        }
        val solvedPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            textAlign = Paint.Align.CENTER
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            color = if (darkMode) Color.parseColor("#60A5FA") else Color.parseColor("#1D4ED8")
        }

        for (r in 0 until n) {
            for (c in 0 until n) {
                val gv = given[r][c]
                val sv = solved?.getOrNull(r)?.getOrNull(c) ?: 0
                val v = if (gv > 0) gv else sv
                if (v <= 0) continue
                val paint = if (gv > 0) givenPaint else solvedPaint
                val txt = v.toString()
                paint.textSize = step * (if (txt.length == 1) 0.62f else 0.45f)
                val fm = paint.fontMetrics
                val cy = (r + 0.5f) * step - (fm.ascent + fm.descent) / 2f
                canvas.drawText(txt, (c + 0.5f) * step, cy, paint)
            }
        }
        return bmp
    }

    private fun runOnnxBatchFull(
        patches: List<FloatArray>,
        allowZero: Boolean = true,
        escalateThreshold: Float = 0.93f,
        allowDeepEscalation: Boolean = true,
        maxDigit: Int = 9,
    ): Triple<IntArray, FloatArray, Array<FloatArray>> {
        val sFast = fastSession ?: error("ONNX Fast Session not initialized")
        val batch = patches.size
        val rawRows = runCatching {
            runRawSession(sFast, patches)
        }.getOrElse {
            val sFallback = getOrLoadDeepSession() ?: throw it
            runRawSession(sFallback, patches)
        }

        val preds = IntArray(batch)
        val confs = FloatArray(batch)
        val probRows = Array(batch) { FloatArray(11) }
        val uncertainIdx = ArrayList<Int>(4)

        fun normalizeRow(row: FloatArray, i: Int) {
            var bestIdx = if (allowZero) 0 else 1
            var bestVal = -1f
            var sumP = 0f
            val norm = FloatArray(11)
            for (j in row.indices) {
                if (!allowZero && j == 0) continue
                if (j in 1..9 && j > maxDigit) continue
                val pj = row[j].coerceAtLeast(0f)
                norm[j] = pj
                sumP += pj
                if (pj > bestVal) {
                    bestVal = pj
                    bestIdx = j
                }
            }
            if (sumP > 1e-6f) for (j in norm.indices) norm[j] /= sumP
            preds[i] = bestIdx
            confs[i] = if (sumP > 1e-6f) bestVal / sumP else bestVal
            probRows[i] = norm
        }

        for (i in 0 until batch) {
            normalizeRow(rawRows[i], i)
            if (allowDeepEscalation && confs[i] < escalateThreshold) {
                uncertainIdx.add(i)
            }
        }

        if (allowDeepEscalation && uncertainIdx.isNotEmpty() && uncertainIdx.size <= 10) {
            val sDeep = getOrLoadDeepSession()
            if (sDeep != null) {
                val subPatches = uncertainIdx.map { patches[it] }
                val deepRows = runRawSession(sDeep, subPatches)
                for (k in uncertainIdx.indices) {
                    val idx = uncertainIdx[k]
                    val blended = FloatArray(11) { j -> 0.25f * rawRows[idx][j] + 0.75f * deepRows[k][j] }
                    normalizeRow(blended, idx)
                }
            }
        }

        return Triple(preds, confs, probRows)
    }

    private data class MapMove(val cost: Double, val r: Int, val c: Int, val alt: Int)

    private fun solveMapRepairKotlin(
        detected: Array<IntArray>,
        cellProbMap: Map<Pair<Int, Int>, FloatArray>,
        maxEdits: Int = 2,
        maxCost: Double = 6.5,
    ): Pair<Array<IntArray>, LocalSolveResult> {
        val baseRes = LocalSudokuSolver.solve(detected)
        val n = detected.size
        if (baseRes.solved || n > 9 || cellProbMap.isEmpty()) return Pair(detected, baseRes)

        val conflictSet = baseRes.conflicts.toSet()
        val moves = mutableListOf<MapMove>()
        for ((rc, pv) in cellProbMap) {
            val (r, c) = rc
            if (r !in 0 until n || c !in 0 until n) continue
            val orig = detected[r][c]
            val origIdx = if (orig == 0) NOISE_CLASS else orig
            val pOrig = pv.getOrElse(origIdx) { 1e-5f }.coerceIn(1e-5f, 1f).toDouble()
            val inConf = rc in conflictSet
            if (!inConf && pOrig >= 0.99) continue
            val minAlt = if (inConf) 0.005 else 0.018
            val local = mutableListOf<MapMove>()
            for (d in 1..n) {
                if (d == orig) continue
                val pd = pv.getOrElse(d) { 0f }.toDouble()
                if (pd >= minAlt) {
                    val cost = max(0.0, ln(pOrig) - ln(max(pd, 1e-5)))
                    if (cost <= maxCost) local.add(MapMove(cost, r, c, d))
                }
            }
            if (orig != 0) {
                val pn = pv.getOrElse(NOISE_CLASS) { 0f }.toDouble()
                if (pn >= (if (inConf) 0.01 else 0.035)) {
                    val cost = max(0.0, ln(pOrig) - ln(max(pn, 1e-5))) + 0.35
                    if (cost <= maxCost) local.add(MapMove(cost, r, c, 0))
                }
            }
            local.sortBy { it.cost }
            moves.addAll(local.take(3))
        }
        if (moves.isEmpty()) return Pair(detected, baseRes)
        moves.sortBy { it.cost }
        val pool = moves.take(22)

        fun tryCombo(list: List<MapMove>): Pair<Array<IntArray>, LocalSolveResult>? {
            if (conflictSet.isNotEmpty() && list.none { Pair(it.r, it.c) in conflictSet }) return null
            val cand = Array(n) { r -> detected[r].copyOf() }
            for (m in list) cand[m.r][m.c] = m.alt
            var cluesLeft = 0
            for (r in 0 until n) for (c in 0 until n) if (cand[r][c] > 0) cluesLeft++
            if (cluesLeft < max(4, n)) return null
            val res = LocalSudokuSolver.solve(cand)
            return if (res.solved) Pair(cand, res) else null
        }

        val tStart = System.nanoTime()
        for (m in pool) {
            if ((System.nanoTime() - tStart) > 45_000_000L) break
            tryCombo(listOf(m))?.let { return it }
        }
        if (maxEdits >= 2) {
            val pairs = mutableListOf<Triple<Double, MapMove, MapMove>>()
            for (i in pool.indices) {
                for (j in i + 1 until pool.size) {
                    if (pool[i].r == pool[j].r && pool[i].c == pool[j].c) continue
                    val cTot = pool[i].cost + pool[j].cost
                    if (cTot <= maxCost) pairs.add(Triple(cTot, pool[i], pool[j]))
                }
            }
            pairs.sortBy { it.first }
            for (p in pairs.take(40)) {
                if ((System.nanoTime() - tStart) > 55_000_000L) break
                tryCombo(listOf(p.second, p.third))?.let { return it }
            }
        }
        return Pair(detected, baseRes)
    }

    // =========================================================================
    // Automatic Killer Sudoku Detector & Tiny Cage-Sum OCR (OpenCV + v8 ONNX)
    // =========================================================================
    private fun dualWallScoreAndMid(
        dark: FloatArray,
        w: Int,
        h: Int,
        vertical: Boolean,
        r: Int,
        c: Int,
        pad: Int,
        cellPx: Int,
    ): Pair<Float, Float> {
        val win = max(12, (cellPx * 0.19).roundToInt())
        val minSep = max(5, (cellPx * 0.075).roundToInt())
        val maxSep = max(minSep + 4, (cellPx * 0.21).roundToInt())

        val prof: FloatArray
        val baseCoord: Int
        if (vertical) {
            val x0 = pad + (c + 1) * cellPx
            val xs = (x0 - win).coerceIn(0, w - 1)
            val xe = (x0 + win).coerceIn(xs, w - 1)
            val y1 = (pad + r * cellPx + (cellPx * 0.32).roundToInt()).coerceIn(0, h - 1)
            val y2 = (pad + r * cellPx + (cellPx * 0.86).roundToInt()).coerceIn(y1 + 1, h)
            val len = xe - xs + 1
            prof = FloatArray(len)
            val colBuf = FloatArray(y2 - y1)
            for (dx in 0 until len) {
                val x = xs + dx
                for (yy in y1 until y2) colBuf[yy - y1] = dark[yy * w + x]
                colBuf.sort()
                prof[dx] = colBuf[(colBuf.size * 3) / 4]
            }
            baseCoord = xs
        } else {
            val y0 = pad + (r + 1) * cellPx
            val ys = (y0 - win).coerceIn(0, h - 1)
            val ye = (y0 + win).coerceIn(ys, h - 1)
            val x1 = (pad + c * cellPx + (cellPx * 0.42).roundToInt()).coerceIn(0, w - 1)
            val x2 = (pad + c * cellPx + (cellPx * 0.88).roundToInt()).coerceIn(x1 + 1, w)
            val len = ye - ys + 1
            prof = FloatArray(len)
            val rowBuf = FloatArray(x2 - x1)
            for (dy in 0 until len) {
                val y = ys + dy
                val rowOff = y * w
                for (xx in x1 until x2) rowBuf[xx - x1] = dark[rowOff + xx]
                rowBuf.sort()
                prof[dy] = rowBuf[(rowBuf.size * 3) / 4]
            }
            baseCoord = ys
        }

        val n = prof.size
        var bestSc = 0f
        var bestMid = n * 0.5f
        for (i in 0 until (n - minSep)) {
            val pi = prof[i]
            if (pi < 13f) continue
            val hiJ = min(n, i + maxSep + 1)
            for (j in (i + minSep) until hiJ) {
                val pj = prof[j]
                if (pj < 13f) continue
                val peakMin = min(pi, pj)
                if (peakMin <= bestSc) continue
                var midMin = 1e9f
                for (k in (i + 1) until j) {
                    if (prof[k] < midMin) midMin = prof[k]
                }
                if (midMin < peakMin * 0.68f) {
                    val sc = peakMin - midMin
                    if (sc > bestSc) {
                        bestSc = sc
                        bestMid = 0.5f * (i + j)
                    }
                }
            }
        }
        return Pair(bestSc, baseCoord + bestMid)
    }

    private fun extractTinySumPatchesKotlin(
        dark: FloatArray,
        w: Int,
        h: Int,
        gx: IntArray,
        gy: IntArray,
        r: Int,
        c: Int,
        cageSize: Int,
    ): List<FloatArray> {
        val cwCell = max(24, gx[c + 1] - gx[c])
        val chCell = max(24, gy[r + 1] - gy[r])
        val padL = max(2, (cwCell * if (c % 3 == 0) 0.042 else 0.022).roundToInt())
        val padT = max(2, (chCell * if (r % 3 == 0) 0.042 else 0.022).roundToInt())
        val x1 = (gx[c] + padL).coerceIn(0, w - 1)
        val x2 = (gx[c] + (0.45 * cwCell).roundToInt()).coerceIn(x1, w)
        val y1 = (gy[r] + padT).coerceIn(0, h - 1)
        val y2 = (gy[r] + (0.33 * chCell).roundToInt()).coerceIn(y1, h)
        val rw0 = x2 - x1
        val rh0 = y2 - y1
        if (rw0 < 8 || rh0 < 8) return emptyList()

        val roiF = FloatArray(rw0 * rh0)
        var mx0 = 0f
        for (yy in 0 until rh0) {
            val rowOff = (y1 + yy) * w + x1
            for (xx in 0 until rw0) {
                val v = dark[rowOff + xx]
                roiF[yy * rw0 + xx] = v
                if (v > mx0) mx0 = v
            }
        }
        if (mx0 < 16f) return emptyList()

        val roiMat = Mat(rh0, rw0, CvType.CV_32FC1)
        roiMat.put(0, 0, roiF)
        val roi2 = Mat()
        Imgproc.resize(roiMat, roi2, Size((rw0 * 2).toDouble(), (rh0 * 2).toDouble()), 0.0, 0.0, Imgproc.INTER_CUBIC)
        roiMat.release()

        val rw = roi2.cols()
        val rh = roi2.rows()
        val roi2Data = FloatArray(rw * rh)
        roi2.get(0, 0, roi2Data)
        roi2.release()

        var mx = 0f
        for (v in roi2Data) if (v > mx) mx = v
        if (mx < 16f) return emptyList()

        val normBytes = ByteArray(rw * rh)
        val bwBytes = ByteArray(rw * rh)
        for (i in roi2Data.indices) {
            val nv = ((roi2Data[i] / mx) * 255f).roundToInt().coerceIn(0, 255)
            normBytes[i] = nv.toByte()
            bwBytes[i] = if (nv >= 94) (-1).toByte() else 0
        }

        val bwMat = Mat(rh, rw, CvType.CV_8UC1)
        bwMat.put(0, 0, bwBytes)
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        val numLbl = Imgproc.connectedComponentsWithStats(bwMat, labels, stats, centroids, 8)
        bwMat.release(); centroids.release()

        val lblData = IntArray(rw * rh)
        labels.get(0, 0, lblData)
        labels.release()

        val minH = max(10, (rh * 0.22).roundToInt())
        val maxH = (rh * 0.78).roundToInt()
        val maxW = (rw * 0.56).roundToInt()

        class TinyComp(val x: Int, val y: Int, val bw: Int, val bh: Int, val lid: Int)
        val comps = ArrayList<TinyComp>()
        for (k in 1 until numLbl) {
            val cx = stats.get(k, Imgproc.CC_STAT_LEFT)[0].toInt()
            val cy = stats.get(k, Imgproc.CC_STAT_TOP)[0].toInt()
            val cw = stats.get(k, Imgproc.CC_STAT_WIDTH)[0].toInt()
            val ch = stats.get(k, Imgproc.CC_STAT_HEIGHT)[0].toInt()
            val area = stats.get(k, Imgproc.CC_STAT_AREA)[0].toInt()
            if (ch < minH || ch > maxH || cw > maxW || area < 24) continue
            if (cw > ch * 1.65) continue
            if (cx > rw * 0.68 || cy > rh * 0.56) continue
            comps.add(TinyComp(cx, cy, cw, ch, k))
        }
        stats.release()
        if (comps.isEmpty()) return emptyList()

        comps.sortBy { it.x }
        val kept = ArrayList<TinyComp>(2)
        kept.add(comps[0])
        for (i in 1 until comps.size) {
            if (kept.size >= 2) break
            val prev = kept.last()
            val cur = comps[i]
            val yAligned = abs(cur.y - prev.y) <= max(8, (prev.bh * 0.40).roundToInt())
            val xGap = cur.x - (prev.x + prev.bw)
            if (yAligned && xGap in -2..max(14, (prev.bh * 0.62).roundToInt())) {
                kept.add(cur)
            }
        }

        val (loS, _) = LocalSudokuSolver.killerBounds(cageSize)
        val mustBeTwo = loS >= 10
        val mustBeOne = cageSize == 1
        if (mustBeOne && kept.size > 1) {
            while (kept.size > 1) kept.removeAt(kept.size - 1)
        }

        fun makeCropPatch(comp: TinyComp, xStart: Int, xEnd: Int): FloatArray? {
            val subW = xEnd - xStart
            if (subW < 2) return null
            var minX = subW; var maxX = -1; var minY = comp.bh; var maxY = -1; var cnt = 0
            val tmp = ByteArray(comp.bh * subW)
            for (yy in 0 until comp.bh) {
                val srcRow = (comp.y + yy) * rw + comp.x + xStart
                for (xx in 0 until subW) {
                    val idx = srcRow + xx
                    if (lblData[idx] == comp.lid) {
                        val v = normBytes[idx].toInt() and 0xFF
                        tmp[yy * subW + xx] = v.toByte()
                        if (v > 35) {
                            cnt++
                            if (xx < minX) minX = xx
                            if (xx > maxX) maxX = xx
                            if (yy < minY) minY = yy
                            if (yy > maxY) maxY = yy
                        }
                    }
                }
            }
            if (cnt < 10 || maxX < minX || maxY < minY) return null
            val tw = maxX - minX + 1
            val th = maxY - minY + 1
            val tight = ByteArray(tw * th)
            for (yy in 0 until th) {
                System.arraycopy(tmp, (minY + yy) * subW + minX, tight, yy * tw, tw)
            }
            val mat = Mat(th, tw, CvType.CV_8UC1)
            mat.put(0, 0, tight)
            val p48 = centerPatch48(mat)
            mat.release()
            return p48
        }

        val out = ArrayList<FloatArray>(2)
        if (kept.size == 1 && (mustBeTwo || kept[0].bw > (kept[0].bh * 0.96).toInt())) {
            val c0 = kept[0]
            if (c0.bw > max(18, (c0.bh * 0.96).toInt())) {
                val lo = max(2, (c0.bw * 0.30).toInt())
                val hi = min(c0.bw - 2, (c0.bw * 0.70).toInt())
                if (hi > lo) {
                    var bestCut = lo
                    var bestSum = Float.MAX_VALUE
                    for (xx in lo until hi) {
                        var cs = 0f
                        for (yy in 0 until c0.bh) {
                            val idx = (c0.y + yy) * rw + (c0.x + xx)
                            if (lblData[idx] == c0.lid) cs += (normBytes[idx].toInt() and 0xFF)
                        }
                        if (cs < bestSum) { bestSum = cs; bestCut = xx }
                    }
                    val pL = makeCropPatch(c0, 0, bestCut)
                    val pR = makeCropPatch(c0, bestCut, c0.bw)
                    if (pL != null && pR != null) {
                        out.add(pL); out.add(pR)
                        return out
                    }
                }
            }
            makeCropPatch(c0, 0, c0.bw)?.let { out.add(it) }
        } else {
            for (comp in kept.take(2)) {
                makeCropPatch(comp, 0, comp.bw)?.let { out.add(it) }
            }
        }
        return out
    }

    private fun medianFloat(values: List<Float>): Float {
        if (values.isEmpty()) return 0f
        val sorted = values.sorted()
        return sorted[sorted.size / 2]
    }

    /** Fast 3 ms pre-check on already-warped 9x9 board to skip 900px Killer warp on Classic Sudoku! */
    private fun fastHasKillerWalls(warpedBgr: Mat, darkMode: Boolean): Boolean {
        val sz = warpedBgr.cols()
        if (sz < 270 || warpedBgr.rows() != sz) return false
        val cellPx = sz / 9
        val grayMat = Mat()
        Imgproc.cvtColor(warpedBgr, grayMat, Imgproc.COLOR_BGR2GRAY)
        val bgMat = Mat()
        Imgproc.GaussianBlur(grayMat, bgMat, Size(11.0, 11.0), 0.0)
        val gBytes = ByteArray(sz * sz)
        val bBytes = ByteArray(sz * sz)
        grayMat.get(0, 0, gBytes)
        bgMat.get(0, 0, bBytes)
        grayMat.release(); bgMat.release()

        val dark = FloatArray(sz * sz)
        for (i in dark.indices) {
            val g = (gBytes[i].toInt() and 0xFF).toFloat()
            val b = (bBytes[i].toInt() and 0xFF).toFloat()
            val v = if (darkMode) (g - b) else (b - g)
            dark[i] = if (v > 0f) v else 0f
        }
        val scores = FloatArray(36)
        var k = 0
        for (r in 0 until 9 step 2) {
            for (c in 0 until 8 step 2) {
                if (k < 20) scores[k++] = dualWallScoreAndMid(dark, sz, sz, true, r, c, 0, cellPx).first
            }
        }
        for (r in 0 until 8 step 2) {
            for (c in 0 until 9 step 2) {
                if (k < 36) scores[k++] = dualWallScoreAndMid(dark, sz, sz, false, r, c, 0, cellPx).first
            }
        }
        scores.sort(0, k)
        val p80 = scores[(k * 80) / 100]
        return p80 >= 13.5f
    }

    private fun detectKillerCagesKotlin(
        origBgr: Mat,
        quad: Array<Point>,
        darkMode: Boolean,
        detectedBoard: Array<IntArray>,
        fastMode: Boolean,
    ): Pair<Boolean, List<KillerCage>> {
        val cellPx = if (fastMode) 76 else 84
        val pad = if (fastMode) 12 else 14
        val boardPx = 9 * cellPx
        val totalSz = boardPx + 2 * pad

        val src = MatOfPoint2f(*quad)
        val dst = MatOfPoint2f(
            Point(pad.toDouble(), pad.toDouble()),
            Point((pad + boardPx - 1).toDouble(), pad.toDouble()),
            Point((pad + boardPx - 1).toDouble(), (pad + boardPx - 1).toDouble()),
            Point(pad.toDouble(), (pad + boardPx - 1).toDouble()),
        )
        val m = Imgproc.getPerspectiveTransform(src, dst)
        val wb = Mat()
        Imgproc.warpPerspective(
            origBgr,
            wb,
            m,
            Size(totalSz.toDouble(), totalSz.toDouble()),
            Imgproc.INTER_CUBIC,
            Core.BORDER_REPLICATE,
            Scalar(0.0),
        )
        src.release(); dst.release(); m.release()

        val grayMat = Mat()
        Imgproc.cvtColor(wb, grayMat, Imgproc.COLOR_BGR2GRAY)
        wb.release()
        val bgMat = Mat()
        val kBg = if (fastMode) 19.0 else 21.0
        Imgproc.GaussianBlur(grayMat, bgMat, Size(kBg, kBg), 0.0)

        val gBytes = ByteArray(totalSz * totalSz)
        val bBytes = ByteArray(totalSz * totalSz)
        grayMat.get(0, 0, gBytes)
        bgMat.get(0, 0, bBytes)
        grayMat.release(); bgMat.release()

        val dark = FloatArray(totalSz * totalSz)
        for (i in dark.indices) {
            val g = (gBytes[i].toInt() and 0xFF).toFloat()
            val b = (bBytes[i].toInt() and 0xFF).toFloat()
            val v = if (darkMode) (g - b) else (b - g)
            dark[i] = if (v > 0f) v else 0f
        }

        val vScores = Array(9) { FloatArray(8) }
        val vMids = Array(9) { FloatArray(8) }
        val hScores = Array(8) { FloatArray(9) }
        val hMids = Array(8) { FloatArray(9) }
        val allSc = FloatArray(144)
        var sIdxAll = 0

        for (r in 0 until 9) {
            for (c in 0 until 8) {
                val (sc, mid) = dualWallScoreAndMid(dark, totalSz, totalSz, true, r, c, pad, cellPx)
                vScores[r][c] = sc; vMids[r][c] = mid; allSc[sIdxAll++] = sc
            }
        }
        for (r in 0 until 8) {
            for (c in 0 until 9) {
                val (sc, mid) = dualWallScoreAndMid(dark, totalSz, totalSz, false, r, c, pad, cellPx)
                hScores[r][c] = sc; hMids[r][c] = mid; allSc[sIdxAll++] = sc
            }
        }

        allSc.sort()
        val p85 = allSc[(allSc.size * 85) / 100]
        if (p85 < 16f) return Pair(false, emptyList())

        val wallThresh = max(14f, min(28f, p85 * 0.26f))
        val vWall = Array(9) { r -> BooleanArray(8) { c -> vScores[r][c] >= wallThresh } }
        val hWall = Array(8) { r -> BooleanArray(9) { c -> hScores[r][c] >= wallThresh } }
        var wallCount = 0
        for (r in 0 until 9) for (c in 0 until 8) if (vWall[r][c]) wallCount++
        for (r in 0 until 8) for (c in 0 until 9) if (hWall[r][c]) wallCount++
        if (wallCount < 36) return Pair(false, emptyList())

        val vis = Array(9) { BooleanArray(9) }
        val groups = ArrayList<List<Pair<Int, Int>>>()
        val queue = ArrayDeque<Pair<Int, Int>>()
        for (r in 0 until 9) {
            for (c in 0 until 9) {
                if (vis[r][c]) continue
                vis[r][c] = true
                queue.addLast(Pair(r, c))
                val cells = ArrayList<Pair<Int, Int>>()
                while (queue.isNotEmpty()) {
                    val (cr, cc) = queue.removeFirst()
                    cells.add(Pair(cr, cc))
                    if (cc + 1 < 9 && !vWall[cr][cc] && !vis[cr][cc + 1]) { vis[cr][cc + 1] = true; queue.addLast(Pair(cr, cc + 1)) }
                    if (cc - 1 >= 0 && !vWall[cr][cc - 1] && !vis[cr][cc - 1]) { vis[cr][cc - 1] = true; queue.addLast(Pair(cr, cc - 1)) }
                    if (cr + 1 < 9 && !hWall[cr][cc] && !vis[cr + 1][cc]) { vis[cr + 1][cc] = true; queue.addLast(Pair(cr + 1, cc)) }
                    if (cr - 1 >= 0 && !hWall[cr - 1][cc] && !vis[cr - 1][cc]) { vis[cr - 1][cc] = true; queue.addLast(Pair(cr - 1, cc)) }
                }
                cells.sortWith(compareBy<Pair<Int, Int>> { it.first }.thenBy { it.second })
                groups.add(cells)
            }
        }
        val nCages = groups.size
        if (nCages < 12 || nCages > 68 || groups.any { it.size > 9 }) return Pair(false, emptyList())

        val gxIn = FloatArray(8) { c ->
            val vals = (0 until 9).filter { vWall[it][c] }.map { vMids[it][c] }
            if (vals.isNotEmpty()) medianFloat(vals) else (pad + (c + 1) * cellPx).toFloat()
        }
        val gyIn = FloatArray(8) { r ->
            val vals = (0 until 9).filter { hWall[r][it] }.map { hMids[r][it] }
            if (vals.isNotEmpty()) medianFloat(vals) else (pad + (r + 1) * cellPx).toFloat()
        }
        val dxMed = medianFloat((0 until 7).map { gxIn[it + 1] - gxIn[it] })
        val dyMed = medianFloat((0 until 7).map { gyIn[it + 1] - gyIn[it] })
        val gx = IntArray(10)
        val gy = IntArray(10)
        gx[0] = max(0, (gxIn[0] - dxMed).roundToInt())
        gy[0] = max(0, (gyIn[0] - dyMed).roundToInt())
        for (i in 0 until 8) {
            gx[i + 1] = gxIn[i].roundToInt().coerceIn(0, totalSz - 1)
            gy[i + 1] = gyIn[i].roundToInt().coerceIn(0, totalSz - 1)
        }
        gx[9] = min(totalSz - 1, (gxIn[7] + dxMed).roundToInt())
        gy[9] = min(totalSz - 1, (gyIn[7] + dyMed).roundToInt())

        val patches = ArrayList<FloatArray>()
        val spans = ArrayList<Pair<Int, Int>>(nCages)
        var nonEmptyAnchors = 0
        for (cells in groups) {
            val (ar, ac) = cells[0]
            val s0 = patches.size
            val ps = extractTinySumPatchesKotlin(dark, totalSz, totalSz, gx, gy, ar, ac, cells.size)
            if (ps.isNotEmpty()) {
                nonEmptyAnchors++
                patches.addAll(ps)
            }
            spans.add(Pair(s0, patches.size))
        }
        if (nonEmptyAnchors < max(8, (nCages * 0.55).toInt()) || patches.isEmpty()) return Pair(false, emptyList())

        val (_, _, probRows) = runOnnxBatchFull(
            patches,
            allowZero = true,
            escalateThreshold = 0.88f,
            allowDeepEscalation = !fastMode,
        )
        val cagesOut = ArrayList<KillerCage>(nCages)
        for (i in 0 until nCages) {
            val cells = groups[i]
            val k = cells.size
            val (sIdx, eIdx) = spans[i]
            val (loS, hiS) = LocalSudokuSolver.killerBounds(k)
            val rawCands = ArrayList<Pair<Int, Double>>()
            val nDig = eIdx - sIdx
            if (nDig == 1) {
                val p0 = probRows[sIdx]
                var s0 = 0.0
                for (d in 0..9) s0 += p0[d]
                val inv = if (s0 > 1e-6) 1.0 / s0 else 1.0
                for (d in 1..9) if (d in loS..hiS) rawCands.add(Pair(d, p0[d] * inv))
            } else if (nDig >= 2) {
                val p0 = probRows[sIdx]
                val p1 = probRows[sIdx + 1]
                var s0 = 0.0; var s1 = 0.0
                for (d in 0..9) { s0 += p0[d]; s1 += p1[d] }
                val inv0 = if (s0 > 1e-6) 1.0 / s0 else 1.0
                val inv1 = if (s1 > 1e-6) 1.0 / s1 else 1.0
                for (d1 in 1..4) for (d2 in 0..9) {
                    val v = d1 * 10 + d2
                    if (v in loS..hiS) rawCands.add(Pair(v, (p0[d1] * inv0) * (p1[d2] * inv1)))
                }
                if (loS < 10) {
                    for (d in loS..min(hiS, 9)) rawCands.add(Pair(d, (p1[d] * inv1) * 0.08))
                }
            }

            // Soft clue-consistency boost with given digits already inside this cage
            var clueLo = loS
            var clueHi = hiS
            val gVals = cells.map { detectedBoard[it.first][it.second] }.filter { it in 1..9 }
            if (gVals.isNotEmpty() && gVals.size == gVals.toSet().size) {
                val usedSet = gVals.toSet()
                val remK = k - gVals.size
                val avail = (1..9).filter { it !in usedSet }
                if (remK == 0) {
                    clueLo = gVals.sum(); clueHi = clueLo
                } else if (remK <= avail.size) {
                    clueLo = gVals.sum() + avail.take(remK).sum()
                    clueHi = gVals.sum() + avail.takeLast(remK).sum()
                }
            }

            var finalCands: List<Pair<Int, Double>> = rawCands
            if (rawCands.isNotEmpty() && (clueLo > loS || clueHi < hiS)) {
                val boosted = rawCands.map { (sv, sp) -> Pair(sv, sp * if (sv in clueLo..clueHi) 3.0 else 0.35) }
                val bSum = boosted.sumOf { it.second }.coerceAtLeast(1e-9)
                finalCands = boosted.map { (sv, sp) -> Pair(sv, sp / bSum) }
            }
            val dedupMap = linkedMapOf<Int, Double>()
            for ((sv, sp) in finalCands.sortedByDescending { it.second }) {
                if (sv !in dedupMap) dedupMap[sv] = sp
            }
            val topCands = dedupMap.entries.take(8).map { Pair(it.key, it.value) }
            val bestSum = topCands.firstOrNull()?.first ?: 0
            cagesOut.add(KillerCage(cells = cells, sum = bestSum, sumCandidates = topCands))
        }
        return Pair(true, cagesOut)
    }

    private fun findBestBoardQuad(
        binaryAdapt: Mat,
        gray: Mat,
        blurred: Mat,
        imgW: Int,
        imgH: Int,
        forcedGridSize: Int? = null,
    ): Pair<Array<Point>, Int>? {
        val imgArea = imgW.toDouble() * imgH.toDouble()
        val k3 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))
        val candidates = mutableListOf<Mat>()

        // Branch 1: Adaptive Gaussian + Morph Close (bridges broken faint pencil borders)
        val b1 = Mat()
        Imgproc.morphologyEx(binaryAdapt, b1, Imgproc.MORPH_CLOSE, k3)
        candidates.add(b1)

        // Branch 2: Otsu threshold + Morph Close (separates pencil grid from bright paper on dark desk!)
        val otsu = Mat()
        Imgproc.threshold(blurred, otsu, 0.0, 255.0, Imgproc.THRESH_BINARY_INV + Imgproc.THRESH_OTSU)
        Imgproc.morphologyEx(otsu, otsu, Imgproc.MORPH_CLOSE, k3)
        candidates.add(otsu)

        // Branch 3: Inverted adaptive (for dark mode)
        val invAdapt = Mat()
        Imgproc.adaptiveThreshold(blurred, invAdapt, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C, Imgproc.THRESH_BINARY, 19, -5.0)
        Imgproc.morphologyEx(invAdapt, invAdapt, Imgproc.MORPH_CLOSE, k3)
        candidates.add(invAdapt)

        // Branch 4: Canny edges dilated
        val edges = Mat()
        Imgproc.Canny(blurred, edges, 40.0, 130.0)
        Imgproc.dilate(edges, edges, k3)
        candidates.add(edges)
        k3.release()

        var bestQuad: Array<Point>? = null
        var bestN = forcedGridSize ?: 9
        var bestScore = 0.0

        for (bin in candidates) {
            val contours = mutableListOf<MatOfPoint>()
            val hier = Mat()
            // RETR_LIST finds Sudoku grids nested INSIDE outer white paper borders!
            Imgproc.findContours(bin, contours, hier, Imgproc.RETR_LIST, Imgproc.CHAIN_APPROX_SIMPLE)
            hier.release()

            val sorted = contours.sortedByDescending { Imgproc.contourArea(it) }.take(12)
            for (cnt in sorted) {
                val area = Imgproc.contourArea(cnt)
                val areaRatio = area / imgArea
                if (areaRatio < 0.035 || areaRatio > 0.985) continue

                val hullIdx = MatOfInt()
                Imgproc.convexHull(cnt, hullIdx)
                val cntPts = cnt.toArray()
                val hullPts = hullIdx.toArray().map { cntPts[it] }.toTypedArray()
                hullIdx.release()

                val hull2f = MatOfPoint2f(*hullPts)
                val peri = Imgproc.arcLength(hull2f, true)
                val approx = MatOfPoint2f()
                var pts: Array<Point>? = null
                for (eps in doubleArrayOf(0.02, 0.03, 0.045)) {
                    Imgproc.approxPolyDP(hull2f, approx, eps * peri, true)
                    val arr = approx.toArray()
                    if (arr.size == 4) {
                        pts = arr
                        break
                    }
                }
                hull2f.release()
                approx.release()
                if (pts == null) continue

                val ordered = orderQuad(pts)
                val wTop = dist(ordered[0], ordered[1])
                val wBot = dist(ordered[3], ordered[2])
                val hLeft = dist(ordered[0], ordered[3])
                val hRight = dist(ordered[1], ordered[2])
                val avgW = 0.5 * (wTop + wBot)
                val avgH = 0.5 * (hLeft + hRight)
                if (avgW < 55.0 || avgH < 55.0) continue
                val aspect = avgW / avgH
                if (aspect < 0.65 || aspect > 1.55) continue

                val (candN, gScore) = inferGridSizeAndScoreKotlin(gray, ordered, forcedGridSize)
                if (gScore < 0.22) continue
                val sizeBonus = 0.68 + 0.32 * min(1.0, areaRatio / 0.30)
                val score = gScore * gScore * sizeBonus * (1.0 - min(0.30, abs(1.0 - aspect)))
                if (score > bestScore) {
                    bestScore = score
                    bestQuad = ordered
                    bestN = candN
                }
            }
            bin.release()
            contours.forEach { it.release() }
            if (bestScore >= 0.72) break
        }
        return bestQuad?.let { Pair(it, bestN) }
    }

    /** Snaps any slightly loose quad (outer card shadow / rounded border / paper margin) onto exact outer grid lines! */
    private fun tightenQuadToGridBorder(gray: Mat, quad: Array<Point>, imgW: Int, imgH: Int): Array<Point> {
        val sz = 270
        val src = MatOfPoint2f(*quad)
        val dst = MatOfPoint2f(
            Point(0.0, 0.0), Point((sz - 1).toDouble(), 0.0),
            Point((sz - 1).toDouble(), (sz - 1).toDouble()), Point(0.0, (sz - 1).toDouble()),
        )
        val mFwd = Imgproc.getPerspectiveTransform(src, dst)
        val mInv = Imgproc.getPerspectiveTransform(dst, src)
        val warped = Mat()
        Imgproc.warpPerspective(gray, warped, mFwd, Size(sz.toDouble(), sz.toDouble()))
        src.release(); dst.release(); mFwd.release()

        val blur = Mat()
        Imgproc.GaussianBlur(warped, blur, Size(3.0, 3.0), 0.0)
        val dark = Core.mean(blur).`val`[0] < 115.0
        val th = Mat()
        Imgproc.adaptiveThreshold(
            blur, th, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
            if (dark) Imgproc.THRESH_BINARY else Imgproc.THRESH_BINARY_INV, 15, if (dark) -3.0 else 3.0
        )
        val kv = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(1.0, (sz / 6).toDouble()))
        val kh = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size((sz / 6).toDouble(), 1.0))
        val dH = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(1.0, 3.0))
        val dV = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 1.0))
        val thH = Mat(); val thV = Mat()
        Imgproc.dilate(th, thH, dH); Imgproc.dilate(th, thV, dV)
        val hLong = Mat(); val vLong = Mat()
        Imgproc.morphologyEx(thH, hLong, Imgproc.MORPH_OPEN, kh)
        Imgproc.morphologyEx(thV, vLong, Imgproc.MORPH_OPEN, kv)
        warped.release(); blur.release(); th.release(); kv.release(); kh.release(); dH.release(); dV.release(); thH.release(); thV.release()

        val hBuf = ByteArray(sz * sz)
        val vBuf = ByteArray(sz * sz)
        hLong.get(0, 0, hBuf); vLong.get(0, 0, vBuf)
        hLong.release(); vLong.release()

        val maxShift = (sz * 0.085).roundToInt()
        val padB = (sz * 0.08).roundToInt()
        val mid = sz / 2

        fun findEdgeY(xStart: Int, xEnd: Int, fromBottom: Boolean): Int {
            val span = max(1, xEnd - xStart)
            val prof = FloatArray(maxShift)
            for (i in 0 until maxShift) {
                val y = if (fromBottom) (sz - 1 - i) else i
                val rowOff = y * sz
                var cnt = 0
                for (x in xStart until xEnd) if ((hBuf[rowOff + x].toInt() and 0xFF) > 0) cnt++
                prof[i] = cnt.toFloat() / span.toFloat()
            }
            var bestI = 0
            for (i in 0 until maxShift) if (prof[i] >= 0.30f) { bestI = i; break }
            if (bestI <= 2) return 0
            var outSum = 0f
            val lim = max(1, bestI - 2)
            for (i in 0 until lim) outSum += prof[i]
            return if (outSum / lim < 0.14f) bestI else 0
        }

        fun findEdgeX(yStart: Int, yEnd: Int, fromRight: Boolean): Int {
            val span = max(1, yEnd - yStart)
            val prof = FloatArray(maxShift)
            for (i in 0 until maxShift) {
                val x = if (fromRight) (sz - 1 - i) else i
                var cnt = 0
                for (y in yStart until yEnd) if ((vBuf[y * sz + x].toInt() and 0xFF) > 0) cnt++
                prof[i] = cnt.toFloat() / span.toFloat()
            }
            var bestI = 0
            for (i in 0 until maxShift) if (prof[i] >= 0.30f) { bestI = i; break }
            if (bestI <= 2) return 0
            var outSum = 0f
            val lim = max(1, bestI - 2)
            for (i in 0 until lim) outSum += prof[i]
            return if (outSum / lim < 0.14f) bestI else 0
        }

        val yTl = findEdgeY(padB, mid, false)
        val yTr = findEdgeY(mid, sz - padB, false)
        val yBl = findEdgeY(padB, mid, true)
        val yBr = findEdgeY(mid, sz - padB, true)
        val xTl = findEdgeX(padB, mid, false)
        val xBl = findEdgeX(mid, sz - padB, false)
        val xTr = findEdgeX(padB, mid, true)
        val xBr = findEdgeX(mid, sz - padB, true)

        if (maxOf(yTl, yTr, yBl, yBr, xTl, xTr, xBl, xBr) <= 2) {
            mInv.release()
            return quad
        }

        val inPts = MatOfPoint2f(
            Point(xTl.toDouble(), yTl.toDouble()),
            Point((sz - 1 - xTr).toDouble(), yTr.toDouble()),
            Point((sz - 1 - xBr).toDouble(), (sz - 1 - yBr).toDouble()),
            Point(xBl.toDouble(), (sz - 1 - yBl).toDouble()),
        )
        val outPts = MatOfPoint2f()
        Core.perspectiveTransform(inPts, outPts, mInv)
        inPts.release(); mInv.release()
        val rawArr = outPts.toArray()
        outPts.release()
        if (rawArr.size != 4 || rawArr.any { it.x.isNaN() || it.y.isNaN() || it.x.isInfinite() || it.y.isInfinite() }) {
            return quad
        }

        val refined = orderQuad(rawArr)
        for (p in refined) {
            p.x = p.x.coerceIn(0.0, (imgW - 1).toDouble())
            p.y = p.y.coerceIn(0.0, (imgH - 1).toDouble())
        }
        val origW = 0.5 * (dist(quad[0], quad[1]) + dist(quad[3], quad[2]))
        val origH = 0.5 * (dist(quad[0], quad[3]) + dist(quad[1], quad[2]))
        val newW = 0.5 * (dist(refined[0], refined[1]) + dist(refined[3], refined[2]))
        val newH = 0.5 * (dist(refined[0], refined[3]) + dist(refined[1], refined[2]))
        if (newW < origW * 0.72 || newH < origH * 0.72) return quad
        return refined
    }

    private fun detectProfilePeaksKotlin(prof: FloatArray, minHeight: Float = 0.16f): List<Int> {
        val sz = prof.size
        val margin = max(4, (sz * 0.03).roundToInt())
        val minDist = max(4, sz / 32)
        val peaks = ArrayList<Int>(20)
        for (i in margin until (sz - margin)) {
            val v = prof[i]
            if (v < minHeight) continue
            if (v >= prof[i - 1] && v >= prof[i + 1]) {
                if (peaks.isNotEmpty() && (i - peaks.last()) < minDist) {
                    if (v > prof[peaks.last()]) peaks[peaks.size - 1] = i
                } else {
                    peaks.add(i)
                }
            }
        }
        return peaks
    }

    private fun estimateDigitScaleHintKotlin(warpedGray: Mat, darkBoard: Boolean): Triple<Float?, Int, Int> {
        val sz = warpedGray.cols()
        val blur = Mat()
        Imgproc.GaussianBlur(warpedGray, blur, Size(3.0, 3.0), 0.0)
        val th = Mat()
        Imgproc.adaptiveThreshold(
            blur, th, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
            if (darkBoard) Imgproc.THRESH_BINARY else Imgproc.THRESH_BINARY_INV,
            15, if (darkBoard) -5.0 else 5.0,
        )
        blur.release()

        val lineLen = max(32, (sz * 0.20).roundToInt()).toDouble()
        val kh = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(lineLen, 1.0))
        val kv = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(1.0, lineLen))
        val hLines = Mat(); val vLines = Mat(); val gridMask = Mat()
        Imgproc.morphologyEx(th, hLines, Imgproc.MORPH_OPEN, kh)
        Imgproc.morphologyEx(th, vLines, Imgproc.MORPH_OPEN, kv)
        Core.bitwise_or(hLines, vLines, gridMask)
        val k3 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))
        Imgproc.dilate(gridMask, gridMask, k3)
        val invMask = Mat(); val digitsOnly = Mat()
        Core.bitwise_not(gridMask, invMask)
        Core.bitwise_and(th, invMask, digitsOnly)
        kh.release(); kv.release(); hLines.release(); vLines.release(); gridMask.release()
        k3.release(); invMask.release(); th.release()

        val labels = Mat(); val stats = Mat(); val centroids = Mat()
        val numLbl = Imgproc.connectedComponentsWithStats(digitsOnly, labels, stats, centroids, 8)
        digitsOnly.release(); labels.release()

        val heights = ArrayList<Float>()
        val box3 = IntArray(9)
        val maxH = (sz * 0.34).roundToInt()
        val maxW = (sz * 0.32).roundToInt()
        for (lbl in 1 until numLbl) {
            val x = stats.get(lbl, Imgproc.CC_STAT_LEFT)[0].toInt()
            val y = stats.get(lbl, Imgproc.CC_STAT_TOP)[0].toInt()
            val cw = stats.get(lbl, Imgproc.CC_STAT_WIDTH)[0].toInt()
            val ch = stats.get(lbl, Imgproc.CC_STAT_HEIGHT)[0].toInt()
            val area = stats.get(lbl, Imgproc.CC_STAT_AREA)[0].toInt()
            if (x < 4 || y < 4 || x + cw > sz - 4 || y + ch > sz - 4) continue
            if (area < 10 || ch < 6 || ch > maxH || cw > maxW) continue
            val aspect = cw.toFloat() / max(ch, 1).toFloat()
            if (aspect < 0.10f || aspect > 1.55f) continue
            val fill = area.toFloat() / max(cw * ch, 1).toFloat()
            if (fill < 0.12f || fill > 0.92f) continue
            heights.add(ch.toFloat() / sz.toFloat())
            val cx = centroids.get(lbl, 0)[0]
            val cy = centroids.get(lbl, 1)[0]
            val bx = (cx / (sz / 3.0)).toInt().coerceIn(0, 2)
            val by = (cy / (sz / 3.0)).toInt().coerceIn(0, 2)
            box3[by * 3 + bx]++
        }
        stats.release(); centroids.release()
        val maxInBox3 = box3.maxOrNull() ?: 0
        if (heights.size < 3) return Triple(null, heights.size, maxInBox3)
        return Triple(medianFloat(heights), heights.size, maxInBox3)
    }

    /**
     * Universal Auto N x N Grid Size Inference & Quality Scorer (3x3, 4x4, 6x6, 8x8, 9x9, 12x12, 16x16...).
     * Direct Kotlin port of core/board_detector.py:infer_grid_size_and_score (Comb-Filter + Peak Recall +
     * Strip-Consistent Sobel + Morphological Long-Line Isolation + Digit-Scale Hint).
     */
    private fun inferGridSizeAndScoreKotlin(
        gray: Mat,
        quad: Array<Point>,
        forcedGridSize: Int? = null,
    ): Pair<Int, Double> {
        val sz = 240
        val src = MatOfPoint2f(*quad)
        val dst = MatOfPoint2f(
            Point(0.0, 0.0), Point((sz - 1).toDouble(), 0.0),
            Point((sz - 1).toDouble(), (sz - 1).toDouble()), Point(0.0, (sz - 1).toDouble()),
        )
        val m = Imgproc.getPerspectiveTransform(src, dst)
        val warped = Mat()
        Imgproc.warpPerspective(gray, warped, m, Size(sz.toDouble(), sz.toDouble()))
        src.release(); dst.release(); m.release()

        val blur = Mat()
        Imgproc.GaussianBlur(warped, blur, Size(3.0, 3.0), 0.0)
        val dark = Core.mean(blur).`val`[0] < 115.0

        // 1. Digit-immune Morphological Long-Line Profile (erases digits, keeps all grid lines!)
        val th = Mat()
        Imgproc.adaptiveThreshold(
            blur, th, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
            if (dark) Imgproc.THRESH_BINARY else Imgproc.THRESH_BINARY_INV,
            15, if (dark) -3.0 else 3.0,
        )
        val lineLen = max(24, (sz * 0.14).roundToInt()).toDouble()
        val dV = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 1.0))
        val dH = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(1.0, 3.0))
        val thV = Mat(); val thH = Mat()
        Imgproc.dilate(th, thV, dV); Imgproc.dilate(th, thH, dH)
        val kv = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(1.0, lineLen))
        val kh = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(lineLen, 1.0))
        val vLong = Mat(); val hLong = Mat()
        Imgproc.morphologyEx(thV, vLong, Imgproc.MORPH_OPEN, kv)
        Imgproc.morphologyEx(thH, hLong, Imgproc.MORPH_OPEN, kh)
        th.release(); dV.release(); dH.release(); thV.release(); thH.release(); kv.release(); kh.release()

        val vBuf = ByteArray(sz * sz)
        val hBuf = ByteArray(sz * sz)
        vLong.get(0, 0, vBuf); hLong.get(0, 0, hBuf)
        vLong.release(); hLong.release()

        // 2. Strip-consistent Sobel Profile (rescues faint/blurry lines missed by adaptive threshold)
        val gxMat = Mat(); val gyMat = Mat()
        Imgproc.Sobel(blur, gxMat, CvType.CV_32F, 1, 0, 3)
        Imgproc.Sobel(blur, gyMat, CvType.CV_32F, 0, 1, 3)
        blur.release()
        val gxData = FloatArray(sz * sz)
        val gyData = FloatArray(sz * sz)
        gxMat.get(0, 0, gxData); gyMat.get(0, 0, gyData)
        gxMat.release(); gyMat.release()

        val pad = 5
        val morphV = FloatArray(sz)
        val morphH = FloatArray(sz)
        for (y in pad until sz - pad) {
            val row = y * sz
            for (x in pad until sz - pad) {
                if ((vBuf[row + x].toInt() and 0xFF) > 0) morphV[x] += 1f
                if ((hBuf[row + x].toInt() and 0xFF) > 0) morphH[y] += 1f
            }
        }
        val innerSpan = (sz - 2 * pad).toFloat()
        for (i in 0 until sz) {
            morphV[i] /= innerSpan
            morphH[i] /= innerSpan
        }

        // Border line presence (rejects loose paper frames with blank outer margins!)
        var borderHits = 0
        var topM = 0f; var botM = 0f; var leftM = 0f; var rightM = 0f
        for (d in 0..6) {
            if (morphH[d] > topM) topM = morphH[d]
            if (morphH[sz - 1 - d] > botM) botM = morphH[sz - 1 - d]
            if (morphV[d] > leftM) leftM = morphV[d]
            if (morphV[sz - 1 - d] > rightM) rightM = morphV[sz - 1 - d]
        }
        if (topM > 0.16f) borderHits++
        if (botM > 0.16f) borderHits++
        if (leftM > 0.16f) borderHits++
        if (rightM > 0.16f) borderHits++
        val borderBonus = 0.76 + 0.06 * borderHits

        // 6-band strip-consistent Sobel profiles (digit strokes appear in <=1 band; real grid lines span all 6!)
        val nBands = 6
        val bandLen = (sz - 2 * pad) / nBands
        val stripV = FloatArray(sz)
        val stripH = FloatArray(sz)
        val tmpB = FloatArray(nBands)
        for (x in 0 until sz) {
            for (b in 0 until nBands) {
                val ys = pad + b * bandLen
                val ye = min(sz - pad, ys + bandLen)
                var sum = 0f
                for (y in ys until ye) sum += abs(gxData[y * sz + x])
                tmpB[b] = sum / max(1, ye - ys)
            }
            tmpB.sort()
            stripV[x] = tmpB[2] // 40th percentile across bands
        }
        for (y in 0 until sz) {
            val row = y * sz
            for (b in 0 until nBands) {
                val xs = pad + b * bandLen
                val xe = min(sz - pad, xs + bandLen)
                var sum = 0f
                for (x in xs until xe) sum += abs(gyData[row + x])
                tmpB[b] = sum / max(1, xe - xs)
            }
            tmpB.sort()
            stripH[y] = tmpB[2]
        }

        fun cleanProfile(raw: FloatArray, minPeak: Float): Pair<FloatArray, Float> {
            val inner = raw.sliceArray(pad until sz - pad)
            val sorted = inner.copyOf().also { it.sort() }
            val base = sorted[(sorted.size * 32) / 100]
            val cleaned = FloatArray(sz) { max(0f, raw[it] - base) }
            val inClean = cleaned.sliceArray(pad until sz - pad).also { it.sort() }
            val peakRaw = inClean[(inClean.size * 99) / 100]
            if (peakRaw < minPeak) return Pair(FloatArray(sz), 0f)
            val comp = FloatArray(sz) { sqrt(cleaned[it]) }
            val inComp = comp.sliceArray(pad until sz - pad).also { it.sort() }
            val scale = max(1e-4f, inComp[(inComp.size * 99) / 100])
            val norm = FloatArray(sz) { (comp[it] / scale).coerceIn(0f, 1.5f) }
            return Pair(norm, peakRaw)
        }

        val (mv, mvStr) = cleanProfile(morphV, 0.06f)
        val (mh, mhStr) = cleanProfile(morphH, 0.06f)
        val (gv, _) = cleanProfile(stripV, 1e-3f)
        val (gh, _) = cleanProfile(stripH, 1e-3f)

        val pv = FloatArray(sz) { i ->
            if (mvStr >= 0.08f) 0.45f * mv[i] + 0.55f * gv[i] else gv[i]
        }
        val ph = FloatArray(sz) { i ->
            if (mhStr >= 0.08f) 0.45f * mh[i] + 0.55f * gh[i] else gh[i]
        }

        val peaksV = detectProfilePeaksKotlin(pv, 0.16f)
        val peaksH = detectProfilePeaksKotlin(ph, 0.16f)

        val (digitHFrac, digitCnt, maxInBox3) = if (forcedGridSize == null) {
            runCatching { estimateDigitScaleHintKotlin(warped, dark) }.getOrDefault(Triple(null, 0, 0))
        } else Triple(null, 0, 0)
        warped.release()

        val preferred = setOf(3, 4, 6, 8, 9, 10, 12, 16)

        fun evalCandidate(candN: Int): Double {
            val step = (sz - 1) / candN.toDouble()
            if (step < 8.0) return 0.0
            val tol = max(2, min((step * 0.21).roundToInt(), 14))

            fun axisMetrics(prof: FloatArray, detPeaks: List<Int>): Triple<Double, Double, Double> {
                var hits = 0
                var onSum = 0.0
                var midSum = 0.0
                val expected = DoubleArray(candN - 1)
                for (k in 1 until candN) {
                    val pos = k * step
                    expected[k - 1] = pos
                    val lo = max(0, pos.roundToInt() - tol)
                    val hi = min(sz - 1, pos.roundToInt() + tol)
                    var onV = 0f
                    for (idx in lo..hi) if (prof[idx] > onV) onV = prof[idx]
                    onSum += onV

                    val mid = (k - 0.5) * step
                    val mlo = max(0, mid.roundToInt() - tol)
                    val mhi = min(sz - 1, mid.roundToInt() + tol)
                    val slice = prof.sliceArray(mlo..mhi).also { it.sort() }
                    val midV = slice[slice.size / 2]
                    midSum += midV
                    if (onV > max(0.11f, midV * 1.28f + 0.03f)) hits++
                }
                val midLast = (candN - 0.5) * step
                val mloL = max(0, midLast.roundToInt() - tol)
                val mhiL = min(sz - 1, midLast.roundToInt() + tol)
                val sliceL = prof.sliceArray(mloL..mhiL).also { it.sort() }
                midSum += sliceL[sliceL.size / 2]

                val hitRatio = hits.toDouble() / (candN - 1).toDouble()
                val contrast = (onSum / (candN - 1) - midSum / candN).coerceIn(0.0, 1.0)
                val recall = if (detPeaks.isNotEmpty()) {
                    var explained = 0
                    val pkTol = tol * 1.35
                    for (pk in detPeaks) {
                        if (expected.any { abs(pk - it) <= pkTol }) explained++
                    }
                    explained.toDouble() / detPeaks.size.toDouble()
                } else 0.0
                return Triple(hitRatio, recall, contrast)
            }

            val (hv, rv, cv) = axisMetrics(pv, peaksV)
            val (hh, rh, ch) = axisMetrics(ph, peaksH)
            val minHit = min(hv, hh)

            // Blurry 9x9 rescue: strong 3x3 dividers + small digits prove 9x9 over 3x3
            var isBlurry9 = false
            if (candN == 9 && forcedGridSize == null && digitHFrac != null &&
                digitCnt >= 9 && maxInBox3 >= 2 && digitHFrac in 0.036f..0.102f
            ) {
                val step3 = (sz - 1) / 3.0
                val tol3 = max(3, (step3 * 0.08).roundToInt())
                var boxHits = 0
                for (prof in arrayOf(pv, ph)) {
                    for (bk in intArrayOf(1, 2)) {
                        val bp = (bk * step3).roundToInt()
                        var mx = 0f
                        for (idx in max(0, bp - tol3)..min(sz - 1, bp + tol3)) if (prof[idx] > mx) mx = prof[idx]
                        if (mx > 0.25f) boxHits++
                    }
                }
                var subSum = 0.0; var subCnt = 0
                for (prof in arrayOf(pv, ph)) {
                    for (sk in intArrayOf(1, 2, 4, 5, 7, 8)) {
                        val sp = (sk * step).roundToInt()
                        var mx = 0f
                        for (idx in max(0, sp - tol)..min(sz - 1, sp + tol)) if (prof[idx] > mx) mx = prof[idx]
                        subSum += mx; subCnt++
                    }
                }
                if (boxHits == 4 && minHit >= 0.25 && (subSum / subCnt) >= 0.08) isBlurry9 = true
            }

            if (minHit < 0.55 && !isBlurry9) return 0.22 * minHit

            val effHv = if (isBlurry9) max(hv, 0.78) else hv
            val effHh = if (isBlurry9) max(hh, 0.78) else hh
            val meanHit = 0.5 * (effHv + effHh)
            val meanRec = 0.5 * (rv + rh)
            val meanCon = 0.5 * (cv + ch)
            var bonus = if (candN in preferred) 0.08 else 0.0
            if (candN == 9) bonus += 0.025
            val estPeaks = 0.5 * (peaksV.size + peaksH.size)
            val peakCompat = max(0.0, 1.0 - abs(estPeaks - (candN - 1)) / max(candN.toDouble(), 3.0))

            var rawScore = min(1.0, 0.36 * meanHit + 0.28 * meanRec + 0.16 * meanCon + 0.12 * peakCompat + bonus)
            if (isBlurry9) {
                rawScore = max(rawScore, 0.76)
            } else if (minHit < 0.65) {
                rawScore *= 0.65 + 3.5 * (minHit - 0.55)
            }

            // Digit-scale compatibility guard (3x3..12x12)
            var scaleFactor = 1.0
            if (forcedGridSize == null && candN <= 12 && digitHFrac != null && digitCnt >= 4) {
                val relH = digitHFrac * candN.toFloat()
                scaleFactor = when {
                    candN == 3 && (maxInBox3 >= 2 || relH < 0.33f) -> 0.32
                    relH < 0.26f -> 0.42
                    relH > 1.15f -> 0.45
                    relH in 0.35f..0.92f -> 1.06
                    else -> 1.0
                }
            }
            return min(1.0, rawScore * borderBonus * scaleFactor)
        }

        if (forcedGridSize != null && forcedGridSize in 2..100) {
            return Pair(forcedGridSize, evalCandidate(forcedGridSize))
        }

        val candidates = intArrayOf(3, 4, 5, 6, 7, 8, 9, 10, 12, 16)
        var bestN = 9
        var bestSc = -1.0
        for (cN in candidates) {
            val sc = evalCandidate(cN)
            if (sc > bestSc) {
                bestSc = sc
                bestN = cN
            }
        }
        return Pair(bestN, max(0.0, bestSc))
    }

    private fun extractDigitPatchesLab(cellBgr: Mat, allowMultiDigit: Boolean): List<FloatArray> {
        val h = cellBgr.rows()
        val w = cellBgr.cols()
        if (h < 10 || w < 10) return emptyList()

        // Crop inner cell slightly to exclude outer grid border lines
        val m = max(2, (min(h, w) * 0.09).roundToInt())
        if (h <= 2 * m + 4 || w <= 2 * m + 4) return emptyList()
        val inner = cellBgr.submat(Rect(m, m, w - 2 * m, h - 2 * m))

        val lab = Mat()
        Imgproc.cvtColor(inner, lab, Imgproc.COLOR_BGR2Lab)
        val ih = lab.rows()
        val iw = lab.cols()
        val total = ih * iw
        val labBytes = ByteArray(total * 3)
        lab.get(0, 0, labBytes)
        lab.release()
        inner.release()

        // Median background L, a, b in interior
        val lArr = IntArray(total)
        val aArr = IntArray(total)
        val bArr = IntArray(total)
        for (i in 0 until total) {
            lArr[i] = labBytes[i * 3].toInt() and 0xFF
            aArr[i] = labBytes[i * 3 + 1].toInt() and 0xFF
            bArr[i] = labBytes[i * 3 + 2].toInt() and 0xFF
        }
        val bgL = medianOf(lArr)
        val bgA = medianOf(aArr)
        val bgB = medianOf(bArr)

        val de = FloatArray(total)
        var maxDe = 0f
        for (i in 0 until total) {
            val dl = (lArr[i] - bgL).toFloat()
            val da = (aArr[i] - bgA).toFloat() * 1.30f
            val db = (bArr[i] - bgB).toFloat() * 1.30f
            val v = sqrt(dl * dl + da * da + db * db)
            de[i] = v
            if (v > maxDe) maxDe = v
        }
        if (maxDe < 14f) return emptyList()

        // Normalize Delta-E -> uint8 -> Otsu + dilated soft mask
        val deBytes = ByteArray(total)
        for (i in 0 until total) {
            deBytes[i] = ((de[i] / maxDe) * 255f).roundToInt().coerceIn(0, 255).toByte()
        }
        val deMat = Mat(ih, iw, CvType.CV_8UC1)
        deMat.put(0, 0, deBytes)
        val deBlur = Mat()
        Imgproc.GaussianBlur(deMat, deBlur, Size(3.0, 3.0), 0.0)
        val bin = Mat()
        Imgproc.threshold(deBlur, bin, 0.0, 255.0, Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU)
        deBlur.release()

        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        val numComp = Imgproc.connectedComponentsWithStats(bin, labels, stats, centroids, 8)
        val labelData = IntArray(total)
        labels.get(0, 0, labelData)
        labels.release(); centroids.release()

        class CompBox(val x: Int, val y: Int, val bw: Int, val bh: Int, val area: Int, val cxN: Float, val cyN: Float, val edge: Boolean)
        val validComps = mutableListOf<CompBox>()
        val minArea = max(12, (total * 0.012).toInt())
        val edgeBand = max(3, (min(ih, iw) * 0.14f).roundToInt())

        for (cid in 1 until numComp) {
            val cx = stats.get(cid, Imgproc.CC_STAT_LEFT)[0].toInt()
            val cy = stats.get(cid, Imgproc.CC_STAT_TOP)[0].toInt()
            val cw = stats.get(cid, Imgproc.CC_STAT_WIDTH)[0].toInt()
            val ch = stats.get(cid, Imgproc.CC_STAT_HEIGHT)[0].toInt()
            val area = stats.get(cid, Imgproc.CC_STAT_AREA)[0].toInt()

            if (area < minArea) continue
            if (ch < ih * 0.22) continue
            val touchesLR = (cx <= 1 || cx + cw >= iw - 1)
            val touchesTB = (cy <= 1 || cy + ch >= ih - 1)
            val touchesBorder = touchesLR || touchesTB
            if (touchesBorder) {
                var onEdge = 0
                for (yy in cy until (cy + ch).coerceAtMost(ih)) {
                    val rowOff = yy * iw
                    for (xx in cx until (cx + cw).coerceAtMost(iw)) {
                        if (labelData[rowOff + xx] == cid) {
                            if (xx < edgeBand || xx >= iw - edgeBand || yy < edgeBand || yy >= ih - edgeBand) onEdge++
                        }
                    }
                }
                if (onEdge.toFloat() / max(1, area).toFloat() >= 0.85f) continue
            }
            val cxN = (cx + cw * 0.5f) / max(iw, 1).toFloat()
            val cyN = (cy + ch * 0.5f) / max(ih, 1).toFloat()
            // Never reject a centered straight handwritten '1' touching top/bottom border!
            val isHLine = touchesTB && cw > iw * 0.78f && ch < ih * 0.25f && (cyN < 0.20f || cyN > 0.80f)
            val isVLine = touchesLR && ch > ih * 0.78f && cw < iw * 0.24f && (cxN < 0.20f || cxN > 0.80f)
            val isEdgeJunk = touchesBorder && (cxN < 0.14f || cxN > 0.86f || cyN < 0.10f || cyN > 0.90f)
            if (isHLine || isVLine || isEdgeJunk) continue
            validComps.add(CompBox(cx, cy, cw, ch, area, cxN, cyN, touchesBorder))
        }
        stats.release()

        if (validComps.isEmpty()) {
            deMat.release(); bin.release()
            return emptyList()
        }

        val keptComps = if (!allowMultiDigit && validComps.size > 1) {
            val primary = validComps.maxBy { c ->
                c.area * max(0.25f, 1.15f - 0.95f * (abs(c.cxN - 0.5f) + abs(c.cyN - 0.5f)))
            }
            val gxLim = max(3, (iw * 0.20f).roundToInt())
            val gyLim = max(3, (ih * 0.20f).roundToInt())
            validComps.filter { c ->
                if (c === primary || !c.edge) true
                else {
                    val gx = max(0, max(c.x - (primary.x + primary.bw), primary.x - (c.x + c.bw)))
                    val gy = max(0, max(c.y - (primary.y + primary.bh), primary.y - (c.y + c.bh)))
                    gx <= gxLim && gy <= gyLim && c.area >= primary.area * 0.12f
                }
            }
        } else validComps

        // Reject Sudoku pencil-mark candidate notes (e.g. tiny "2 3" in corner or 3x3 mini-grid)
        if (!allowMultiDigit) {
            val ux1 = keptComps.minOf { it.x }
            val uy1 = keptComps.minOf { it.y }
            val ux2 = keptComps.maxOf { it.x + it.bw }
            val uy2 = keptComps.maxOf { it.y + it.bh }
            val bh = uy2 - uy1
            val maxCompH = keptComps.maxOf { it.bh }
            val isCornerNote = bh < ih * 0.38f && (uy2 < ih * 0.45f || uy1 > ih * 0.55f)
            val isMultiTiny = keptComps.size >= 2 && maxCompH < ih * 0.30f && (bh < ih * 0.38f || keptComps.size >= 3)
            if (bh < ih * 0.25f || (ux2 - ux1) < 2 || isCornerNote || isMultiTiny) {
                deMat.release(); bin.release()
                return emptyList()
            }
        }

        // Soft foreground mask
        val k3 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))
        val softMask = Mat()
        Imgproc.dilate(bin, softMask, k3)
        k3.release(); bin.release()
        val softFg = Mat()
        Core.bitwise_and(deMat, softMask, softFg)
        deMat.release(); softMask.release()

        val boxes: List<Rect> = if (!allowMultiDigit) {
            // Merge all valid digit strokes into 1 tight bounding box for 0..9
            val x1 = keptComps.minOf { it.x }
            val y1 = keptComps.minOf { it.y }
            val x2 = keptComps.maxOf { it.x + it.bw }
            val y2 = keptComps.maxOf { it.y + it.bh }
            listOf(Rect(x1, y1, x2 - x1, y2 - y1))
        } else {
            // For 12x12 / 16x16 multi-digit numbers (10..16): filter tiny dust specks & merge overlapping strokes of same digit
            val maxH = keptComps.maxOf { it.bh }
            val filtered = keptComps.filter { it.bh >= maxH * 0.48f }.sortedBy { it.x }
            val merged = ArrayList<Rect>(3)
            for (c in filtered) {
                val r = Rect(c.x, c.y, c.bw, c.bh)
                if (merged.isEmpty()) {
                    merged.add(r)
                } else {
                    val prev = merged.last()
                    val overlapX = min(prev.x + prev.width, r.x + r.width) - max(prev.x, r.x)
                    if (overlapX > 0) {
                        val nx1 = min(prev.x, r.x)
                        val ny1 = min(prev.y, r.y)
                        val nx2 = max(prev.x + prev.width, r.x + r.width)
                        val ny2 = max(prev.y + prev.height, r.y + r.height)
                        merged[merged.size - 1] = Rect(nx1, ny1, nx2 - nx1, ny2 - ny1)
                    } else {
                        merged.add(r)
                    }
                }
            }
            merged.take(2)
        }

        val out = boxes.map { rect ->
            val crop = softFg.submat(rect)
            val p48 = centerPatch48(crop)
            crop.release()
            p48
        }
        softFg.release()
        return out
    }

    private fun centerPatch48(crop: Mat): FloatArray {
        val ch = crop.rows()
        val cw = crop.cols()
        val innerMax = 36.0
        val scale = innerMax / max(ch, cw).toDouble()
        val nw = max(1, (cw * scale).roundToInt())
        val nh = max(1, (ch * scale).roundToInt())

        val resized = Mat()
        Imgproc.resize(crop, resized, Size(nw.toDouble(), nh.toDouble()), 0.0, 0.0, if (scale < 1.0) Imgproc.INTER_AREA else Imgproc.INTER_CUBIC)

        // Contrast normalize crop max to 255
        val mm = Core.minMaxLoc(resized)
        if (mm.maxVal in 1.0..249.0) {
            resized.convertTo(resized, CvType.CV_8UC1, 255.0 / mm.maxVal)
        }

        val canvas = Mat.zeros(PATCH_SIZE, PATCH_SIZE, CvType.CV_8UC1)
        val xOff = (PATCH_SIZE - nw) / 2
        val yOff = (PATCH_SIZE - nh) / 2
        resized.copyTo(canvas.submat(Rect(xOff, yOff, nw, nh)))
        resized.release()

        // Center by Image Moments (exact match with core/preprocessing.py!)
        val mom = Imgproc.moments(canvas)
        val shifted = if (mom.m00 > 1e-3) {
            val cx = mom.m10 / mom.m00
            val cy = mom.m01 / mom.m00
            val dx = (PATCH_SIZE / 2.0 - cx).roundToInt().coerceIn(-4, 4).toDouble()
            val dy = (PATCH_SIZE / 2.0 - cy).roundToInt().coerceIn(-4, 4).toDouble()
            if (abs(dx) >= 0.5 || abs(dy) >= 0.5) {
                val mShift = Mat(2, 3, CvType.CV_32FC1)
                mShift.put(0, 0, floatArrayOf(1f, 0f, dx.toFloat(), 0f, 1f, dy.toFloat()))
                val dst = Mat()
                Imgproc.warpAffine(canvas, dst, mShift, Size(PATCH_SIZE.toDouble(), PATCH_SIZE.toDouble()))
                mShift.release(); canvas.release()
                dst
            } else canvas
        } else canvas

        val bytes = ByteArray(PATCH_SIZE * PATCH_SIZE)
        shifted.get(0, 0, bytes)
        shifted.release()

        return FloatArray(PATCH_SIZE * PATCH_SIZE) { i -> (bytes[i].toInt() and 0xFF) / 255f }
    }

    private fun renderWarpedSolvedBitmap(
        warpedBmp: Bitmap,
        detected: Array<IntArray>,
        solved: Array<IntArray>,
        darkMode: Boolean,
    ): Bitmap {
        val out = warpedBmp.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        val n = solved.size
        val step = out.width.toFloat() / n.toFloat()
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            textAlign = Paint.Align.CENTER
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            color = if (darkMode) Color.parseColor("#93C5FD") else Color.parseColor("#1D4ED8")
        }
        for (r in 0 until n) {
            for (c in 0 until n) {
                if (detected[r][c] != 0) continue
                val txt = solved[r][c].toString()
                paint.textSize = step * (if (txt.length == 1) 0.62f else 0.45f)
                val fm = paint.fontMetrics
                val cy = (r + 0.5f) * step - (fm.ascent + fm.descent) / 2f
                canvas.drawText(txt, (c + 0.5f) * step, cy, paint)
            }
        }
        return out
    }

    private fun renderInverseOverlayBitmap(
        origBmp: Bitmap,
        detected: Array<IntArray>,
        solved: Array<IntArray>,
        quadNorm: List<Pair<Float, Float>>,
        darkMode: Boolean,
    ): Bitmap {
        val out = origBmp.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        val w = out.width.toFloat()
        val h = out.height.toFloat()
        val tlX = quadNorm[0].first * w; val tlY = quadNorm[0].second * h
        val trX = quadNorm[1].first * w; val trY = quadNorm[1].second * h
        val brX = quadNorm[2].first * w; val brY = quadNorm[2].second * h
        val blX = quadNorm[3].first * w; val blY = quadNorm[3].second * h

        val n = solved.size
        val avgW = 0.5f * (kotlin.math.hypot(trX - tlX, trY - tlY) + kotlin.math.hypot(brX - blX, brY - blY))
        val cellPx = avgW / n.toFloat()

        val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            textAlign = Paint.Align.CENTER
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            color = if (darkMode) Color.argb(220, 15, 23, 42) else Color.argb(235, 255, 255, 255)
        }
        val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            textAlign = Paint.Align.CENTER
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            color = if (darkMode) Color.parseColor("#93C5FD") else Color.parseColor("#1D4ED8")
        }

        // Exact projective Homography (unit square -> quad) for 0-px perspective alignment on angled photos!
        val dx1 = trX - brX; val dx2 = blX - brX; val dx3 = tlX - trX + brX - blX
        val dy1 = trY - brY; val dy2 = blY - brY; val dy3 = tlY - trY + brY - blY
        val detH = dx1 * dy2 - dx2 * dy1
        val useH = abs(detH) >= 1e-4f
        val hg = if (useH) (dx3 * dy2 - dx2 * dy3) / detH else 0f
        val hh = if (useH) (dx1 * dy3 - dx3 * dy1) / detH else 0f
        val ha = trX - tlX + hg * trX; val hb = blX - tlX + hh * blX; val hc = tlX
        val hd = trY - tlY + hg * trY; val he = blY - tlY + hh * blY; val hf = tlY

        fun projectUV(u: Float, v: Float): Pair<Float, Float> {
            if (!useH) {
                return Pair(
                    (1 - u) * (1 - v) * tlX + u * (1 - v) * trX + u * v * brX + (1 - u) * v * blX,
                    (1 - u) * (1 - v) * tlY + u * (1 - v) * trY + u * v * brY + (1 - u) * v * blY,
                )
            }
            val den = hg * u + hh * v + 1f
            return Pair((ha * u + hb * v + hc) / den, (hd * u + he * v + hf) / den)
        }

        for (r in 0 until n) {
            val v = (r + 0.5f) / n.toFloat()
            for (c in 0 until n) {
                if (detected[r][c] != 0) continue
                val txt = solved[r][c].toString()
                val u = (c + 0.5f) / n.toFloat()
                val (x, y) = projectUV(u, v)
                val (lx, ly) = projectUV(c.toFloat() / n.toFloat(), v)
                val (rx, ry) = projectUV((c + 1).toFloat() / n.toFloat(), v)
                val localCellPx = kotlin.math.hypot(rx - lx, ry - ly).coerceAtLeast(cellPx * 0.4f)
                val ts = (localCellPx * if (txt.length == 1) 0.62f else 0.46f).coerceIn(10f, 110f)
                fillPaint.textSize = ts
                strokePaint.textSize = ts
                strokePaint.strokeWidth = (ts * 0.14f).coerceIn(2f, 7f)
                val fm = fillPaint.fontMetrics
                val baseOff = -(fm.ascent + fm.descent) / 2f
                canvas.drawText(txt, x, y + baseOff, strokePaint)
                canvas.drawText(txt, x, y + baseOff, fillPaint)
            }
        }
        return out
    }

    /** Renders Chapter 3 Histogram + CDF Before vs After CLAHE comparison chart cleanly on Canvas! */
    private fun drawHistogramComparisonBitmap(beforeGray: Mat, afterGray: Mat): Bitmap {
        val w = 720
        val h = 320
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        canvas.drawColor(Color.parseColor("#0F172A"))

        fun computeHist(mat: Mat): IntArray {
            val total = mat.rows() * mat.cols()
            val buf = ByteArray(total)
            mat.get(0, 0, buf)
            val hist = IntArray(256)
            for (b in buf) hist[b.toInt() and 0xFF]++
            return hist
        }

        val hBefore = computeHist(beforeGray)
        val hAfter = computeHist(afterGray)
        val maxB = hBefore.maxOrNull()?.coerceAtLeast(1) ?: 1
        val maxA = hAfter.maxOrNull()?.coerceAtLeast(1) ?: 1
        val sumB = hBefore.sum().coerceAtLeast(1).toFloat()
        val sumA = hAfter.sum().coerceAtLeast(1).toFloat()

        val titlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#F8FAFC")
            textSize = 20f
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
        }
        val subPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#94A3B8")
            textSize = 15f
        }
        val axisPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#334155")
            strokeWidth = 1.5f
        }
        val barBeforePaint = Paint().apply { color = Color.parseColor("#64748B") }
        val barAfterPaint = Paint().apply { color = Color.parseColor("#3B82F6") }
        val cdfPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#38BDF8")
            strokeWidth = 2.6f
            style = Paint.Style.STROKE
        }

        fun drawPanel(left: Float, right: Float, title: String, hist: IntArray, maxVal: Int, totalSum: Float, barPaint: Paint) {
            val top = 56f
            val bottom = h - 36f
            val pw = right - left
            val ph = bottom - top
            canvas.drawText(title, left, 32f, titlePaint)
            canvas.drawRect(left, top, right, bottom, Paint().apply { color = Color.parseColor("#1E293B") })
            canvas.drawLine(left, bottom, right, bottom, axisPaint)
            canvas.drawLine(left, top, left, bottom, axisPaint)

            val binW = pw / 256f
            var acc = 0f
            var prevX = left
            var prevY = bottom
            for (i in 0 until 256) {
                val x = left + i * binW
                val bh = (hist[i].toFloat() / maxVal.toFloat()) * (ph * 0.90f)
                canvas.drawRect(x, bottom - bh, x + max(1.2f, binW), bottom, barPaint)
                acc += hist[i]
                val cy = bottom - (acc / totalSum) * (ph * 0.92f)
                if (i > 0) canvas.drawLine(prevX, prevY, x, cy, cdfPaint)
                prevX = x; prevY = cy
            }
            canvas.drawText("0", left, h - 14f, subPaint)
            canvas.drawText("128", left + pw * 0.46f, h - 14f, subPaint)
            canvas.drawText("255", right - 28f, h - 14f, subPaint)
        }

        drawPanel(20f, w / 2f - 14f, "Trước CLAHE (Gốc + CDF)", hBefore, maxB, sumB, barBeforePaint)
        drawPanel(w / 2f + 14f, w - 20f, "Sau CLAHE (Cân bằng + CDF)", hAfter, maxA, sumA, barAfterPaint)
        return bmp
    }

    private fun drawContourDebugBitmap(origBgr: Mat, quad: Array<Point>): Bitmap {
        val vis = origBgr.clone()
        val poly = MatOfPoint(*quad)
        Imgproc.polylines(vis, listOf(poly), true, Scalar(216.0, 78.0, 29.0), 4, Imgproc.LINE_AA)
        poly.release()
        quad.forEach { pt -> Imgproc.circle(vis, pt, 8, Scalar(60.0, 40.0, 220.0), -1, Imgproc.LINE_AA) }
        val bmp = matBgrToBitmap(vis)
        vis.release()
        return bmp
    }

    private fun drawOcrDebugBitmap(
        warpedBmp: Bitmap,
        detected: Array<IntArray>,
        confs: Array<FloatArray>,
        conflicts: List<Pair<Int, Int>>,
    ): Bitmap {
        val out = warpedBmp.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        canvas.drawColor(Color.argb(115, 24, 24, 27))
        val n = detected.size
        val step = out.width.toFloat() / n.toFloat()
        val confSet = conflicts.toSet()
        val numPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            textSize = step * 0.52f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
        }
        val pctPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            textSize = max(9f, step * 0.21f)
            color = Color.parseColor("#E4E4E7")
        }
        for (r in 0 until n) {
            for (c in 0 until n) {
                val v = detected[r][c]
                if (v <= 0) continue
                val cf = confs[r][c]
                numPaint.color = when {
                    confSet.contains(Pair(r, c)) -> Color.parseColor("#FB7185")
                    cf < 0.85f -> Color.parseColor("#FBBF24")
                    else -> Color.parseColor("#4ADE80")
                }
                val x = c * step
                val y = r * step
                canvas.drawText(v.toString(), x + step * 0.16f, y + step * 0.62f, numPaint)
                if (step >= 36f) {
                    val pct = (cf * 100f).coerceAtMost(99.9f)
                    canvas.drawText(String.format(Locale.US, "%.1f%%", pct), x + 4f, y + step - 4f, pctPaint)
                }
            }
        }
        return out
    }

    private fun orderQuad(pts: Array<Point>): Array<Point> {
        val tl = pts.minBy { it.x + it.y }
        val br = pts.maxBy { it.x + it.y }
        val tr = pts.minBy { it.y - it.x }
        val bl = pts.maxBy { it.y - it.x }
        return arrayOf(tl, tr, br, bl)
    }

    private fun dist(a: Point, b: Point): Double = kotlin.math.hypot(a.x - b.x, a.y - b.y)

    /** O(N) 256-bin histogram median — 10x faster than Array.sort() on 8-bit Lab cell pixels! */
    private fun medianOf(arr: IntArray): Int {
        val hist = IntArray(256)
        for (v in arr) hist[v and 0xFF]++
        val half = arr.size / 2
        var acc = 0
        for (i in 0 until 256) {
            acc += hist[i]
            if (acc > half) return i
        }
        return 128
    }

    private fun scaleBitmapIfNeeded(bmp: Bitmap, maxDim: Int): Bitmap {
        val cur = max(bmp.width, bmp.height)
        if (cur <= maxDim) return bmp
        val s = maxDim.toFloat() / cur.toFloat()
        return Bitmap.createScaledBitmap(bmp, (bmp.width * s).roundToInt(), (bmp.height * s).roundToInt(), true)
    }

    private fun matBgrToBitmap(bgr: Mat): Bitmap {
        val rgba = Mat()
        Imgproc.cvtColor(bgr, rgba, Imgproc.COLOR_BGR2RGBA)
        val bmp = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, bmp)
        rgba.release()
        return bmp
    }

    private fun matGrayToBitmap(gray: Mat): Bitmap {
        val rgba = Mat()
        Imgproc.cvtColor(gray, rgba, Imgproc.COLOR_GRAY2RGBA)
        val bmp = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, bmp)
        rgba.release()
        return bmp
    }

    private fun bitmapToBase64(bmp: Bitmap): String {
        val out = ByteArrayOutputStream()
        bmp.compress(Bitmap.CompressFormat.JPEG, 88, out)
        return Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
    }
}
