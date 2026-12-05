# Доводить згенеровані звіти в MS Word: оновлює зміст, зберігає у форматі Word 2013+ (без «режиму сумісності»)
# та робить PDF-копію для перевірки.
# Використання: finalize.ps1 -InDir <папка з .docx> -OutDir <папка для результату>
param([string]$InDir, [string]$OutDir)
$word = New-Object -ComObject Word.Application
$word.Visible = $true
$word.DisplayAlerts = 0
foreach ($f in Get-ChildItem $InDir -Filter *.docx) {
    $doc = $word.Documents.Open($f.FullName, $false, $false, $false)
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.SetCompatibilityMode(15)
    $doc.SaveAs2([ref](Join-Path $OutDir $f.Name), [ref]16)
    $doc.SaveAs2([ref](Join-Path $OutDir ($f.BaseName + ".pdf")), [ref]17)
    "{0}: {1} pages" -f $f.Name, $doc.ComputeStatistics(2)
    $doc.Close([ref]0)
}
$word.Quit()
