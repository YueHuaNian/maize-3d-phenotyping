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
# 第六章的演示只依赖正文中显示的两项得分，不需要访问本地结果表。
$demo = @"
<div id="score-demo">
  <label for="structure-weight">如果把更多分数给整株结构，会怎样？</label>
  <div class="mix"><span>只看叶形</span><input id="structure-weight" type="range" min="0" max="100" value="50" step="1"><span>只看株型</span></div>
  <output for="structure-weight" id="example-total"></output>
  <button type="button" id="score-reset">恢复各占一半</button>
  <p>拖动滑块，用本页显示的数值估算。只改变这一株的演算结果，原表格和排名保持不变。</p>
</div>
<script>
(()=>{
  const input=document.getElementById('structure-weight');
  const total=document.getElementById('example-total');
  function show(){
    const structure=Number(input.value), leaf=100-structure;
    const score=Math.round((structure*__STRUCTURE__+leaf*__LEAF__)/100)/100;
    total.value='叶形 '+leaf+'% ＋ 株型 '+structure+'% → '+score.toFixed(2)+' 分';
    input.setAttribute('aria-valuetext','株型占'+structure+'%');
  }
  input.addEventListener('input',show);
  document.getElementById('score-reset').onclick=()=>{input.value=50;show()};
  show();
})();
</script>
"@
$parts = for ($i=0; $i -lt $docs.Count; $i++) {
    $md = Get-Content -Raw -Encoding utf8 -LiteralPath $docs[$i].FullName
    # 图解版保留参数表、叶宽与标定说明、面积判据，完整推导见仓库内的第七章。
    if ($i -eq 7) { $md = ($md -split '## 公式与实现细节')[0] }
    if ($i -eq 1) { $md = $md -replace '(?m)^!\[.*?overview\.png\)\s*',"[回看首页三幅图](../README.md)`n`n" }
    $md = $md -replace '(?m)^\[手册首页\].*$','' -replace '(?m)^---\s*$',''
    $md = $md -replace '(?m)^\[回到首页\].*$',''
    # 去掉纯源码导航行。以源码链接开头的正文保留文字。
    $md = $md -replace '(?m)^\[[^\]]+\]\([^)]*\.py\)(?:[ \t]*·[ \t]*\[[^\]]+\]\([^)]*\))*[ \t]*\r?$',''
    $md = $md -replace '\[([^\]]+)\]\((?:\.\./)?(?:src|scripts|docs/figures)/[^)]*\.py\)','$1'
    $md = $md -replace '\[完整公式\]\([^)]+\)','完整公式见仓库第 07 章'
    $md = $md -replace '\]\((?:docs/)?03-三维重建\.md#没有扫描点的地方叶面是怎么算出来的\)', '](#regions)'
    $md = $md -replace '\]\(07-参数与依据\.md#怎样区分观测插值和外推\)', '](#region-math)'
    $html = (ConvertFrom-Markdown -InputObject $md).Html
    $html = $html -replace ' id="[^"]*"',''
    $html = $html.Replace('<h2>快速开始</h2>', '<h2 id="quickstart">快速开始</h2>')
    $html = $html.Replace('<h2>输入文件</h2>', '<h2 id="input-files">输入文件</h2>')
    $html = $html.Replace('<h2>把六片叶放回同一株</h2>', '<h2 id="canopy">把六片叶放回同一株</h2>')
    $html = $html.Replace('<h2>没有扫描点的地方，叶面是怎么算出来的？</h2>', '<h2 id="regions">没有扫描点的地方，叶面是怎么算出来的？</h2>')
    $html = $html.Replace('<h3>怎样区分观测、插值和外推</h3>', '<h3 id="region-math">怎样区分观测、插值和外推</h3>')
    $html = $html -replace 'href="[^"]*#(?:快速开始|%E5%BF%AB%E9%80%9F%E5%BC%80%E5%A7%8B)"','href="#quickstart"'
    $html = $html -replace 'href="[^"]*01-[^"]+\.md#[^"]+">输入示例</a>', 'href="#input-files">输入示例</a>'
    $html = $html -replace 'href="[^"]*04-[^"]+\.md#[^"]+">绿线</a>', 'href="#canopy">绿线</a>'
    $html = $html.Replace('<h3>用已有模型预测新植株</h3>', '<h3 id="reuse">用已有模型预测新植株</h3>')
    $html = $html.Replace('<h3>观测到多少宽度</h3>', '<h3 id="width-check">观测到多少宽度</h3>')
    $html = $html -replace 'href="[^"]*07-[^"]+\.md#[^"]+">查看数理依据</a>', 'href="#width-check">查看数理依据</a>'
    $html = $html.Replace('<h3>面积算到哪一步可以停</h3>', '<h3 id="area-check">面积算到哪一步可以停</h3>')
    $html = $html -replace 'href="[^"]*07-[^"]+\.md#[^"]+">((?:查看)?判据推导)</a>', 'href="#area-check">$1</a>'
    $html = $html -replace 'href="(?:\.\./)?scripts/README\.md#[^"]+">复用已有模型</a>', 'href="#reuse">复用已有模型</a>'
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
    if ($i -eq 7) {
        $html = $html.Replace('<h2>参数速查</h2>', '<details><summary>展开参数速查表，查看各项设置和影响</summary>')
        $html = $html.Replace('<h3>为什么把同一片叶转个方向再算一次</h3>', '</details><h2>为什么把同一片叶转个方向再算一次</h2>')
        if (!$html.Contains('</details>')) { throw 'Missing chapter 07 summary boundary' }
    }
    if ($i -eq 6) {
        if (!$html.Contains('<!-- score-demo -->') -or $md -notmatch '综合分 ≈ \(([0-9]+[.][0-9]{2}) \+ ([0-9]+[.][0-9]{2})\)') {
            throw 'Missing worked score example in chapter 06'
        }
        $demoHtml = $demo.Replace('__LEAF__', $Matches[1].Replace('.', '')).Replace('__STRUCTURE__', $Matches[2].Replace('.', ''))
        $html = $html.Replace('<!-- score-demo -->', $demoHtml)
    }
    if ($i -eq 0) {
        $html = $html.Replace('href="https://yuehuanian.github.io/maize-3d-phenotyping/#plant"', 'href="#plant"')
        $html = $html.Replace('href="https://yuehuanian.github.io/maize-3d-phenotyping/"', 'href="#c1"')
        $html = $html.Replace('打开图解手册</a>', '开始阅读</a>')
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
details{margin:1.4em 0}summary{padding:10px 14px;background:#e2f2eb;color:#10473b;font-weight:bold;cursor:pointer}
blockquote,#score-demo{margin:1.6em 0;padding:14px 20px;border-left:4px solid #167561;background:#eef7f3}
blockquote p,#score-demo p{margin:.3em 0}
#score-demo label{display:block;font-size:19px;font-weight:bold}
#score-demo .mix{display:flex;gap:12px;align-items:center;margin:14px 0;font-size:15px}
#score-demo input{accent-color:#087962;flex:1;min-width:55px;cursor:pointer}
#score-demo output{display:inline-block;margin-right:14px;font-weight:bold;color:#075947}
#score-demo button{border:1px solid #a3c7ba;border-radius:6px;background:white;color:#075947;padding:6px 10px;cursor:pointer}
#score-demo p{font-size:14px;color:#456760}
main{margin-left:232px}section{max-width:1010px;margin:0 auto;padding:44px 5%;background:white;border-bottom:7px solid #edf4f0}
h1,h2,h3{line-height:1.4;color:#0c5246}h1{font-size:clamp(24px,3vw,35px);margin:0 0 24px}h2{font-size:23px;margin-top:1.7em}
a{color:#056955;text-underline-offset:4px}img{display:block;width:100%;height:auto;margin:22px auto}
p,li,td{overflow-wrap:anywhere}li{margin-bottom:.6em}strong{color:#105e4c}
.wide,pre{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:15px;min-width:520px}th{background:#def0e9;text-align:left}
th,td{padding:10px 12px;vertical-align:top;border-bottom:1px solid #d9e3df}tr:nth-child(even){background:#f5f9f7}
code{font: .9em/1.6 Consolas,monospace;background:#edf3f2;padding:.12em .24em;border-radius:3px}
pre{padding:16px;background:#143e3b;color:white}pre code{background:none}footer{display:flex;justify-content:space-between;margin-top:3em}
@media(max-width:850px){nav{position:sticky;z-index:2;display:flex;width:auto;white-space:nowrap;padding:6px}nav b,small{display:none}nav a{font-size:15px}main{margin:0}section{padding:28px 5%}section,h2,h3{scroll-margin-top:65px}body{font-size:16px}h1{font-size:24px}td,th{padding:8px}table{min-width:0;font-size:14px}th:first-child{min-width:5em}#c7 table,#c8 table,#c10 table{min-width:520px}}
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
