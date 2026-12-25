package com.nmxla.sudokusolver

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.TimeUnit

object ApiClient {
    private val client: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(8, TimeUnit.SECONDS)
        .writeTimeout(25, TimeUnit.SECONDS)
        .readTimeout(45, TimeUnit.SECONDS)
        .build()

    private fun normalizeUrl(baseUrl: String): String = baseUrl.trim().trimEnd('/')

    suspend fun checkHealth(baseUrl: String): Result<HealthInfo> = withContext(Dispatchers.IO) {
        runCatching {
            val req = Request.Builder()
                .url("${normalizeUrl(baseUrl)}/health")
                .get()
                .build()
            client.newCall(req).execute().use { resp ->
                val body = resp.body?.string() ?: error("Empty response")
                if (!resp.isSuccessful) error("HTTP ${resp.code}: $body")
                val json = JSONObject(body)
                val modelsArr = json.optJSONArray("available_models") ?: JSONArray()
                val models = (0 until modelsArr.length()).map { modelsArr.getString(it) }
                val details = json.optJSONObject("model_details")
                val cnnObj = details?.optJSONObject("cnn")
                val knnObj = details?.optJSONObject("knn")
                HealthInfo(
                    status = json.optString("status", "ok"),
                    availableModels = models,
                    device = json.optString("device", "CPU"),
                    cnnLabel = cnnObj?.optString("label")?.ifBlank { null } ?: "v8 Ultra 6-Arch MoE (48×48)",
                    cnnValAcc = cnnObj?.takeIf { it.has("val_acc") && !it.isNull("val_acc") }?.optDouble("val_acc"),
                    knnValAcc = knnObj?.takeIf { it.has("val_acc") && !it.isNull("val_acc") }?.optDouble("val_acc"),
                )
            }
        }
    }

    suspend fun solveImage(
        baseUrl: String,
        jpegBytes: ByteArray,
        model: String = "cnn",
        includeDebug: Boolean = false,
        gridSize: Int? = null,
    ): Result<SolveResponse> = withContext(Dispatchers.IO) {
        runCatching {
            val builder = MultipartBody.Builder()
                .setType(MultipartBody.FORM)
                .addFormDataPart(
                    "file",
                    "capture.jpg",
                    jpegBytes.toRequestBody("image/jpeg".toMediaType()),
                )
                .addFormDataPart("model", model)
                .addFormDataPart("include_debug", includeDebug.toString())

            if (gridSize != null && gridSize in 2..100) {
                builder.addFormDataPart("grid_size", gridSize.toString())
            }

            val req = Request.Builder()
                .url("${normalizeUrl(baseUrl)}/api/solve-image")
                .post(builder.build())
                .build()

            client.newCall(req).execute().use { resp ->
                val raw = resp.body?.string() ?: error("Empty response")
                if (!resp.isSuccessful) error("HTTP ${resp.code}: $raw")
                parseSolveResponse(JSONObject(raw))
            }
        }
    }

    private val realtimeClient: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(3, TimeUnit.SECONDS)
        .writeTimeout(4, TimeUnit.SECONDS)
        .readTimeout(6, TimeUnit.SECONDS)
        .build()

    suspend fun solveFrameRealtime(
        baseUrl: String,
        jpegBytes: ByteArray,
        model: String = "cnn",
        gridSize: Int? = null,
        trackOnly: Boolean = false,
    ): Result<RealtimeFrameResponse> = withContext(Dispatchers.IO) {
        runCatching {
            val builder = MultipartBody.Builder()
                .setType(MultipartBody.FORM)
                .addFormDataPart(
                    "file",
                    "frame.jpg",
                    jpegBytes.toRequestBody("image/jpeg".toMediaType()),
                )
                .addFormDataPart("model", model)
                .addFormDataPart("track_only", trackOnly.toString())

            if (gridSize != null && gridSize in 2..100) {
                builder.addFormDataPart("grid_size", gridSize.toString())
            }

            val req = Request.Builder()
                .url("${normalizeUrl(baseUrl)}/api/solve-frame")
                .post(builder.build())
                .build()

            realtimeClient.newCall(req).execute().use { resp ->
                val raw = resp.body?.string() ?: error("Empty response")
                if (!resp.isSuccessful) error("HTTP ${resp.code}: $raw")
                val json = JSONObject(raw)
                val quadArr = json.optJSONArray("quad_normalized")
                val quadNorm = if (quadArr != null && quadArr.length() == 4) {
                    (0 until 4).map { i ->
                        val pt = quadArr.getJSONArray(i)
                        Pair(pt.getDouble(0).toFloat(), pt.getDouble(1).toFloat())
                    }
                } else null
                RealtimeFrameResponse(
                    found = json.optBoolean("found", false),
                    status = json.optString("status", "board_not_found"),
                    gridSize = json.optInt("grid_size", 9),
                    boxRows = json.optInt("box_rows", 3),
                    boxCols = json.optInt("box_cols", 3),
                    quadNormalized = quadNorm,
                    detectedBoard = json.optJSONArray("detected_board")?.let { parseIntMatrix(it) },
                    solvedBoard = json.optJSONArray("solved_board")?.let { parseIntMatrix(it) },
                    darkModeDetected = json.optBoolean("dark_mode_detected", false),
                    elapsedMs = json.optDouble("elapsed_ms", 0.0),
                    isKiller = json.optBoolean("is_killer", false),
                    killerCagesCount = json.optInt("killer_cages_count", 0),
                )
            }
        }
    }

    suspend fun reSolve(
        baseUrl: String,
        sessionId: String?,
        board: Array<IntArray>,
    ): Result<ReSolveResponse> = withContext(Dispatchers.IO) {
        runCatching {
            val n = board.size
            val boardArr = JSONArray()
            for (r in 0 until n) {
                val rowArr = JSONArray()
                for (c in 0 until n) rowArr.put(board[r][c])
                boardArr.put(rowArr)
            }
            val payload = JSONObject().apply {
                if (sessionId != null) put("session_id", sessionId)
                put("board", boardArr)
            }
            val req = Request.Builder()
                .url("${normalizeUrl(baseUrl)}/api/re-solve")
                .post(payload.toString().toRequestBody("application/json; charset=utf-8".toMediaType()))
                .build()

            client.newCall(req).execute().use { resp ->
                val raw = resp.body?.string() ?: error("Empty response")
                if (!resp.isSuccessful) error("HTTP ${resp.code}: $raw")
                val json = JSONObject(raw)
                val det = parseIntMatrix(json.getJSONArray("detected_board"))
                ReSolveResponse(
                    status = json.getString("status"),
                    gridSize = json.optInt("grid_size", det.size),
                    detectedBoard = det,
                    solvedBoard = json.optJSONArray("solved_board")?.let { parseIntMatrix(it) },
                    conflicts = parseConflicts(json.optJSONArray("conflicts")),
                    solveTimeMs = json.optDouble("solve_time_ms", 0.0),
                    overlayImageBase64 = json.optString("overlay_image_base64").ifBlank { null },
                    warpedSolvedBase64 = json.optString("warped_solved_base64").ifBlank { null },
                )
            }
        }
    }

    suspend fun fetchLabCompare(
        baseUrl: String,
        sessionId: String,
    ): Result<LabCompareResponse> = withContext(Dispatchers.IO) {
        runCatching {
            val body = MultipartBody.Builder()
                .setType(MultipartBody.FORM)
                .addFormDataPart("session_id", sessionId)
                .build()
            val req = Request.Builder()
                .url("${normalizeUrl(baseUrl)}/api/lab-compare")
                .post(body)
                .build()

            client.newCall(req).execute().use { resp ->
                val raw = resp.body?.string() ?: error("Empty response")
                if (!resp.isSuccessful) error("HTTP ${resp.code}: $raw")
                val json = JSONObject(raw)
                val panelsObj = json.optJSONObject("panels") ?: JSONObject()
                val panels = linkedMapOf<String, String>()
                val keys = panelsObj.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    val v = panelsObj.optString(k)
                    if (v.isNotBlank()) panels[k] = v
                }
                LabCompareResponse(
                    sessionId = json.optString("session_id").ifBlank { null },
                    panels = panels,
                    elapsedMs = json.optDouble("elapsed_ms", 0.0),
                )
            }
        }
    }

    private fun parseSolveResponse(json: JSONObject): SolveResponse {
        val timing = json.optJSONObject("timing_ms")
        val quadArr = json.optJSONArray("quad_normalized")
        val quadNorm = if (quadArr != null && quadArr.length() == 4) {
            (0 until 4).map { i ->
                val pt = quadArr.getJSONArray(i)
                Pair(pt.getDouble(0).toFloat(), pt.getDouble(1).toFloat())
            }
        } else null

        val debugMap = linkedMapOf<String, String>()
        val debugObj = json.optJSONObject("debug_steps")
        if (debugObj != null) {
            val keys = debugObj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                val v = debugObj.optString(k)
                if (v.isNotBlank()) debugMap[k] = v
            }
        }

        val timingMap = linkedMapOf<String, Double>()
        if (timing != null) {
            val tKeys = timing.keys()
            while (tKeys.hasNext()) {
                val k = tKeys.next()
                val v = timing.optDouble(k, -1.0)
                if (v >= 0.0) timingMap[k] = v
            }
        }

        val det = json.optJSONArray("detected_board")?.let { parseIntMatrix(it) }
        return SolveResponse(
            sessionId = json.optString("session_id").ifBlank { null },
            status = json.optString("status", "board_not_found"),
            modelUsed = json.optString("model_used", "cnn"),
            gridSize = json.optInt("grid_size", det?.size ?: 9),
            boxRows = json.optInt("box_rows", 3),
            boxCols = json.optInt("box_cols", 3),
            detectedBoard = det,
            solvedBoard = json.optJSONArray("solved_board")?.let { parseIntMatrix(it) },
            confidences = json.optJSONArray("confidences")?.let { parseFloatMatrix(it) },
            conflicts = parseConflicts(json.optJSONArray("conflicts")),
            quadNormalized = quadNorm,
            darkModeDetected = json.optBoolean("dark_mode_detected", false),
            totalMs = timing?.optDouble("total", 0.0) ?: 0.0,
            nodesExplored = json.optInt("nodes_explored", 0),
            overlayImageBase64 = json.optString("overlay_image_base64").ifBlank { null },
            warpedSolvedBase64 = json.optString("warped_solved_base64").ifBlank { null },
            originalImageBase64 = json.optString("original_image_base64").ifBlank { null },
            debugSteps = debugMap,
            timingBreakdown = timingMap,
            isKiller = json.optBoolean("is_killer", false),
            killerCagesCount = json.optInt("killer_cages_count", 0),
        )
    }

    private fun parseIntMatrix(arr: JSONArray): Array<IntArray> {
        val n = arr.length()
        return Array(n) { r ->
            val row = arr.getJSONArray(r)
            IntArray(row.length()) { c -> row.getInt(c) }
        }
    }

    private fun parseFloatMatrix(arr: JSONArray): Array<FloatArray> {
        val n = arr.length()
        return Array(n) { r ->
            val row = arr.getJSONArray(r)
            FloatArray(row.length()) { c -> row.getDouble(c).toFloat() }
        }
    }

    private fun parseConflicts(arr: JSONArray?): List<Pair<Int, Int>> {
        if (arr == null) return emptyList()
        return (0 until arr.length()).map { i ->
            val pair = arr.getJSONArray(i)
            Pair(pair.getInt(0), pair.getInt(1))
        }
    }
}
