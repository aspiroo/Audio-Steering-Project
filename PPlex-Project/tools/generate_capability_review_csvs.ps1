param(
    [string]$BaseDir = "./PPlex-Project\step4_artifacts\capability_outputs"
)

$ErrorActionPreference = "Stop"

function Convert-TokensToText {
    param([object]$TokenArray)

    if ($null -eq $TokenArray) {
        return ""
    }

    $tokens = @($TokenArray | Where-Object { $_ -ne "PAD" -and $_ -ne "EPAD" })
    $text = ($tokens -join "")

    # Cleanup spacing around punctuation and collapse repeated whitespace.
    $text = $text -replace "\s+([,.;:!?])", '$1'
    $text = $text -replace "\(\s+", "("
    $text = $text -replace "\s+\)", ")"
    $text = $text -replace "\s+", " "

    return $text.Trim()
}

$conditions = @(
    "unsteered",
    "zero_shot",
    "few_shot",
    "caa_steered",
    "lora_finetuned"
)

foreach ($condition in $conditions) {
    $conditionDir = Join-Path $BaseDir $condition
    if (-not (Test-Path $conditionDir)) {
        Write-Warning "Skipping missing folder: $conditionDir"
        continue
    }

    $metaFiles = Get-ChildItem -Path $conditionDir -Filter "*_meta.json" -File | Sort-Object Name
    $rows = @()

    foreach ($metaFile in $metaFiles) {
        $meta = Get-Content -Path $metaFile.FullName -Raw | ConvertFrom-Json

        $outputJsonPath = [string]$meta.output_json
        if (-not (Test-Path $outputJsonPath)) {
            Write-Warning "Missing output json referenced by meta: $outputJsonPath"
            continue
        }

        $outputObj = Get-Content -Path $outputJsonPath -Raw | ConvertFrom-Json

        $whatItSays = ""
        if ($outputObj -is [System.Array]) {
            $whatItSays = Convert-TokensToText -TokenArray $outputObj
        }
        elseif ($null -ne $outputObj.response) {
            $whatItSays = [string]$outputObj.response
        }
        else {
            $whatItSays = [string]$outputObj
        }

        $rows += [pscustomobject]@{
            "what it supposed to say" = [string]$meta.prompt
            "what it says"            = $whatItSays
            "type"                    = $condition
        }
    }

    $outCsv = Join-Path $conditionDir ("capability_review_" + $condition + ".csv")
    $rows | Export-Csv -Path $outCsv -NoTypeInformation -Encoding UTF8
    Write-Output "Created: $outCsv (rows=$($rows.Count))"
}
