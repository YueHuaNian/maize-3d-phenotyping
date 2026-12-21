#requires -Version 7
# 从仓库中经过审阅的 Markdown 和 PNG 构建可单独发送的中文图解版。
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$dest = Join-Path $root 'outputs/玉米三维表型图解.html'
[void][IO.Directory]::CreateDirectory((Split-Path $dest))
$chapters = @(Get-ChildItem -LiteralPath $PSScriptRoot -Filter '0?-*.md' | Sort-Object Name)
if ($chapters.Count -ne 9) { throw 'Expected chapters 01 to 09' }
$docs = @(Get-Item -LiteralPath "$root/README.md") + $chapters + @(Get-Item -LiteralPath "$root/scripts/README.md")
$labels = @('从这里开始','处理全程','清理点云','重建叶面','测量表型','识别叶姿','计算得分','参数依据','运行与复核','参考资料','命令手册')
$nav = for ($i=0; $i -lt $docs.Count; $i++) {
    '<a href="#c{0}"><small>{0:00}</small>{1}</a>' -f $i,$labels[$i]
    if ($i -eq 0) { '<a href="#plant"><small>3D</small>旋转看玉米</a>' }
}
$model = Get-Content -Raw -Encoding utf8 -LiteralPath "$PSScriptRoot/viewer/plant.json"
$scene = $model | ConvertFrom-Json
if ($scene.plant -ne '1-1-2' -or $scene.leaves.Count -ne 6 -or $model.Contains('<')) {
    throw 'Unexpected guide specimen'
}
$viewer = Get-Content -Raw -Encoding utf8 -LiteralPath "$PSScriptRoot/viewer/plant.html"
$parts = for ($i=0; $i -lt $docs.Count; $i++) {
    $md = Get-Content -Raw -Encoding utf8 -LiteralPath $docs[$i].FullName
    # 图解版只保留参数表，完整推导见仓库内的第七章。
    if ($i -eq 7) { $md = ($md -split '## 公式与实现细节')[0] }
    if ($i -eq 1) { $md = $md -replace '(?m)^!\[.*?overview\.png\)\s*',"[回看首页三幅图](../README.md)`n`n" }
    $md = $md -replace '(?m)^\[手册首页\].*$','' -replace '(?m)^---\s*$',''
    $md = $md -replace '(?m)^\[回到首页\].*$',''
    $md = $md -replace '(?m)^\[.*\]\([^\r\n]*\.py\).*$',''
    $md = $md -replace '\[([^\]]+)\]\((?:\.\./)?(?:src|scripts|docs/figures)/[^)]*\.py\)','$1'
    $md = $md -replace '\[完整公式\]\([^)]+\)','完整公式见仓库第 07 章'
    $html = (ConvertFrom-Markdown -InputObject $md).Html
    $html = $html -replace ' id="[^"]*"',''
    $html = $html.Replace('<h3>用已有模型预测新植株</h3>', '<h3 id="reuse">用已有模型预测新植株</h3>')
    $html = $html -replace 'href="#%[^"]+"','href="#reuse"'
    $html = $html -replace 'href="(?:\.\./)?scripts/README\.md[^"]*"','href="#c10"'
    $html = $html -replace 'href="(?:\.\./)?README\.md[^"]*"','href="#c0"'
    $html = $html -replace 'href="(?:\.\./)?(?:docs/)?0([1-9])-[^"]*\.md[^"]*"','href="#c$1"'
    $html = $html -replace '<a href="(?!https?://|#)[^"]*">([^<]*)</a>','$1'
    $html = $html -replace 'src="(?:docs/)?figures/([a-z]+\.png)"',{
        $f = Join-Path $PSScriptRoot ('figures/'+$_.Groups[1].Value)
        'src="data:image/png;base64,'+[Convert]::ToBase64String([IO.File]::ReadAllBytes($f))+'"'
    }
    $html = $html.Replace('<table>','<div class="wide"><table>').Replace('</table>','</table></div>')
    if ($i -eq 0) {
        if (!$html.Contains('<!-- plant-viewer -->')) { throw 'Missing viewer location in README' }
        $html = $html.Replace('<!-- plant-viewer -->', $viewer.Replace('__PLANT_JSON__', $model.Trim()))
    }
    $next = if ($i -lt 10) { $i+1 } else { 0 }
    '<section id="c{0}">{1}<footer><a href="#c0">返回首页</a><a href="#c{2}">{3} →</a></footer></section>' -f $i,$html,$next,$labels[$next]
}
$template = @"
<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>一株玉米，从扫描到评分</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#173843;background:#f6f8f6;font:17px/1.85 "Microsoft YaHei",sans-serif}
nav{position:fixed;top:0;bottom:0;width:232px;background:#103a36;color:white;overflow:auto;padding:38px 20px}
nav b{display:block;font-size:21px;margin:0 10px 24px}nav a{display:block;padding:6px 12px;color:#e5f2ee;text-decoration:none;border-radius:6px}
nav a:hover,nav a.active{background:#256056;color:white}small{font:13px monospace;color:#a0d2c2;padding-right:16px}
main{margin-left:232px}section{max-width:1010px;margin:0 auto;padding:44px 5%;background:white;border-bottom:7px solid #edf4f0}
h1,h2,h3{line-height:1.4;color:#0c5246}h1{font-size:clamp(24px,3vw,35px);margin:0 0 24px}h2{font-size:23px;margin-top:1.7em}
a{color:#056955;text-underline-offset:4px}img{display:block;width:100%;height:auto;margin:22px auto}
p,li,td{overflow-wrap:anywhere}li{margin-bottom:.6em}strong{color:#105e4c}
.wide,pre{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:15px;min-width:520px}th{background:#def0e9;text-align:left}
th,td{padding:10px 12px;vertical-align:top;border-bottom:1px solid #d9e3df}tr:nth-child(even){background:#f5f9f7}
code{font: .9em/1.6 Consolas,monospace;background:#edf3f2;padding:.12em .24em;border-radius:3px}
pre{padding:16px;background:#143e3b;color:white}pre code{background:none}footer{display:flex;justify-content:space-between;margin-top:3em}
@media(max-width:850px){nav{position:sticky;z-index:2;display:flex;width:auto;white-space:nowrap;padding:6px}nav b,small{display:none}nav a{font-size:15px}main{margin:0}section{padding:28px 5%;scroll-margin-top:58px}body{font-size:16px}}
@media print{nav,footer{display:none}main{margin:0}section{break-before:page;padding:0}tr,img{break-inside:avoid}pre{white-space:pre-wrap;color:black}}
</style>
<nav><b>玉米三维表型<br>图解手册</b>$($nav -join '')</nav>
<main>$($parts -join [Environment]::NewLine)</main>
<script>
const links=[...document.querySelectorAll('nav a')];
const sections=[...document.querySelectorAll('section,#plant')];
function highlight(){let current=sections.filter(s=>s.getBoundingClientRect().top<=120).pop()||sections[0];
links.forEach(a=>a.classList.toggle('active',a.hash==='#'+current.id));}
document.addEventListener('scroll',highlight,{passive:true});highlight();
</script></html>
"@
Set-Content -LiteralPath $dest -Encoding utf8NoBOM -Value $template
Write-Output $dest
