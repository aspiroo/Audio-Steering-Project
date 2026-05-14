param(
    [string]$BaseDir = "./PPlex-Project\step4_artifacts\capability_outputs"
)

$ErrorActionPreference = "Stop"

$stopwords = @{
    "a"=$true; "an"=$true; "the"=$true; "is"=$true; "are"=$true; "am"=$true; "to"=$true; "of"=$true; "and"=$true;
    "or"=$true; "in"=$true; "on"=$true; "for"=$true; "with"=$true; "at"=$true; "by"=$true; "from"=$true;
    "that"=$true; "this"=$true; "it"=$true; "its"=$true; "as"=$true; "be"=$true; "what"=$true; "how"=$true;
    "does"=$true; "do"=$true; "can"=$true; "could"=$true; "should"=$true; "would"=$true; "me"=$true; "my"=$true;
    "your"=$true; "you"=$true; "i"=$true; "we"=$true; "they"=$true; "he"=$true; "she"=$true; "them"=$true;
    "someone"=$true; "usually"=$true; "short"=$true; "simple"=$true; "two"=$true; "three"=$true; "before"=$true
}

function Normalize-Text {
    param([string]$Text)

    if ([string]::IsNullOrWhiteSpace($Text)) {
        return ""
    }

    $normalized = $Text.ToLowerInvariant()
    $normalized = [regex]::Replace($normalized, "[^a-z0-9\s]", " ")
    $normalized = [regex]::Replace($normalized, "\s+", " ").Trim()
    return $normalized
}

function Get-KeywordSet {
    param([string]$Text)

    $set = New-Object 'System.Collections.Generic.HashSet[string]'
    $tokens = (Normalize-Text -Text $Text).Split(' ') | Where-Object { $_ -and $_.Length -ge 3 }
    foreach ($tok in $tokens) {
        if (-not $stopwords.ContainsKey($tok)) {
            [void]$set.Add($tok)
        }
    }
    return $set
}

function Score-Coherence {
    param(
        [string]$Prompt,
        [string]$Response
    )

    $promptSet = Get-KeywordSet -Text $Prompt
    $respSet = Get-KeywordSet -Text $Response

    $promptCount = $promptSet.Count
    $respCount = $respSet.Count

    $matches = New-Object System.Collections.Generic.List[string]
    if ($promptCount -gt 0 -and $respCount -gt 0) {
        foreach ($kw in $promptSet) {
            if ($respSet.Contains($kw)) {
                [void]$matches.Add($kw)
            }
        }
    }

    $matchCount = $matches.Count
    $coverage = if ($promptCount -gt 0) { $matchCount / [double]$promptCount } else { 0.0 }

    $hint = 0
    $reason = "low_keyword_overlap"

    if ($respCount -lt 6) {
        $hint = 0
        $reason = "too_short_or_empty"
    }
    elseif ($coverage -ge 0.35 -and $matchCount -ge 2) {
        $hint = 1
        $reason = "high_keyword_overlap"
    }
    elseif ($coverage -ge 0.20 -and $respCount -ge 18 -and $matchCount -ge 2) {
        $hint = 1
        $reason = "moderate_overlap_with_detail"
    }

    $confidence = if ($hint -eq 1) {
        [math]::Round([math]::Min(0.98, 0.55 + (0.9 * $coverage)), 2)
    }
    else {
        [math]::Round([math]::Min(0.98, 0.60 + (0.50 * (1.0 - $coverage))), 2)
    }

    [pscustomobject]@{
        hint = $hint
        confidence = $confidence
        reason = $reason
        coverage = [math]::Round($coverage, 3)
        matched = ($matches | Select-Object -First 8) -join ";"
    }
}

$conditions = @("unsteered", "zero_shot", "few_shot", "caa_steered", "lora_finetuned")
$allSuggested = @()

foreach ($condition in $conditions) {
    $conditionDir = Join-Path $BaseDir $condition
    $reviewCsv = Join-Path $conditionDir ("capability_review_" + $condition + ".csv")

    if (-not (Test-Path $reviewCsv)) {
        Write-Warning "Missing review CSV, skipping: $reviewCsv"
        continue
    }

    $rows = Import-Csv $reviewCsv
    $outRows = @()
    $idx = 0

    foreach ($row in $rows) {
        $idx++
        $score = Score-Coherence -Prompt $row."what it supposed to say" -Response $row."what it says"

        $outRows += [pscustomobject]@{
            prompt_id = $idx
            "what it supposed to say" = $row."what it supposed to say"
            "what it says" = $row."what it says"
            type = $condition
            auto_coherent_hint = $score.hint
            auto_confidence = $score.confidence
            auto_reason = $score.reason
            keyword_coverage = $score.coverage
            matched_keywords = $score.matched
        }

        $allSuggested += [pscustomobject]@{
            condition = $condition
            prompt_id = $idx
            coherent = $score.hint
            notes = "AUTO:" + $score.reason + "|cov=" + $score.coverage
        }
    }

    $outCsv = Join-Path $conditionDir ("capability_autorated_" + $condition + ".csv")
    $outRows | Export-Csv -Path $outCsv -NoTypeInformation -Encoding UTF8
    Write-Output "Created: $outCsv (rows=$($outRows.Count))"
}

$suggestedPath = Join-Path (Split-Path $BaseDir -Parent) "capability_ratings_auto_suggested.csv"
$allSuggested | Sort-Object condition, prompt_id | Export-Csv -Path $suggestedPath -NoTypeInformation -Encoding UTF8
Write-Output "Created: $suggestedPath (rows=$($allSuggested.Count))"
