package com.nmxla.sudokusolver

data class HealthInfo(
    val status: String,
    val availableModels: List<String>,
    val device: String,
    val cnnLabel: String = "v8 Ultra 6-Arch MoE (48×48)",
    val cnnValAcc: Double? = null,
    val knnValAcc: Double? = null,
)

data class KillerCage(
    val cells: List<Pair<Int, Int>>,
    val sum: Int,
    val sumCandidates: List<Pair<Int, Double>> = emptyList(),
)

data class RealtimeFrameResponse(
    val found: Boolean,
    val status: String,
    val gridSize: Int,
    val boxRows: Int,
    val boxCols: Int,
    val quadNormalized: List<Pair<Float, Float>>?,
    val detectedBoard: Array<IntArray>?,
    val solvedBoard: Array<IntArray>?,
    val darkModeDetected: Boolean,
    val elapsedMs: Double,
    val isKiller: Boolean = false,
    val killerCagesCount: Int = 0,
)

data class SolveResponse(
    val sessionId: String?,
    val status: String,
    val modelUsed: String,
    val gridSize: Int,
    val boxRows: Int,
    val boxCols: Int,
    val detectedBoard: Array<IntArray>?,
    val solvedBoard: Array<IntArray>?,
    val confidences: Array<FloatArray>?,
    val conflicts: List<Pair<Int, Int>>,
    val quadNormalized: List<Pair<Float, Float>>?,
    val darkModeDetected: Boolean,
    val totalMs: Double,
    val nodesExplored: Int,
    val overlayImageBase64: String?,
    val warpedSolvedBase64: String?,
    val originalImageBase64: String? = null,
    val debugSteps: Map<String, String>,
    val timingBreakdown: Map<String, Double> = emptyMap(),
    val isKiller: Boolean = false,
    val killerCagesCount: Int = 0,
)

data class ReSolveResponse(
    val status: String,
    val gridSize: Int,
    val detectedBoard: Array<IntArray>,
    val solvedBoard: Array<IntArray>?,
    val conflicts: List<Pair<Int, Int>>,
    val solveTimeMs: Double,
    val overlayImageBase64: String?,
    val warpedSolvedBase64: String?,
)

data class LabCompareResponse(
    val sessionId: String?,
    val panels: Map<String, String>,
    val elapsedMs: Double,
)
