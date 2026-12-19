// 用合成数据和模拟 DOM 检验查看器逻辑，不启动浏览器或外部服务。
// 运行命令：node tests/test_viewer_ui.js
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, '../src/maize_leaf/viewer.html'), 'utf8');
const script = html.split('<script>')[1].split('</script>')[0];
const leaves = ['convergent', 'expanded', 'drooping'].map((key, i) => ({
  leaf_id: i + 1, support_review_required:i===2, midrib_review_required:i===1, midrib_gap_fraction:i===1?.12:0,
  ideotype: {leaf_index_il: 85 - 10 * i, s_angle: .9 - .1 * i, s_proj: .8, s_entropy: .75, s_far_dz: .85,
    class_switch_rate:i===1?.46:0,refit_switch_rate:i===1?.315:0,review_required:i===1,
    ...(i===2?{}:{stem_leaf_angle_deg:20+25*i,theta_target_deg:24+12*i,theta_delta_deg:-4+13*i})},
  classification: {cluster_kmeans: key, cluster_kmeans_lopo_oof: key,
    cluster_lda:i===0?'expanded':key, classifier_disagreement:i===0, lda_prediction:'held_out',
    relative_height: .9 - .3 * i, far_end_height_diff: .4 - .3 * i, stem_leaf_angle_deg: 20 + 25 * i,
    projection_ratio: .5, rel_projected_area: .3 + .3*i, pitch_entropy_b12: .7, coverage_observed: .8,
    coverage_extrapolated: .1, ambiguous_r080: i === 1, lopo_switched: i === 2,
    changed_by_height: i === 2, cluster_without_height: 'expanded', distance_ratio_r: .7},
}));
const payload = {plant: 'p1', info: {
  plant_index: {rank: 2, composite_index_i: 77.4, arch_index_ia: 72.1, leaf_index_il: 82.7,
    rank_p025:1,rank_p975:4,top1_frequency:.535,top3_frequency:.93,most_influential_leaf:2,score_delta_without_leaf:-1.2,
    s_envelope: .55, s_light: .84, s_composition: .80,
    mean_s_angle: .88, mean_s_proj: .80, mean_s_entropy: .75, mean_s_far_dz: .85},
  leaves}, traces: [
  ...leaves.map(l => ({type: 'mesh3d', group: 'surface', leaf_id: l.leaf_id,
    color: '#123456', region_facecolors: ['#abcdef','#fedcba'], face_regions:[0,1], i:[0,0],j:[0,0],k:[0,0], x: [0], y: [0], z: [0]})),
  {type: 'scatter3d', group: 'labels', leaf_ids: [1, 2, 3], x: [0, 1, 2], y: [0, 0, 0], z: [1, .5, 0],
    text: ['L1', 'L2', 'L3'], hovertext: ['a', 'b', 'c'],
    marker: {color: ['blue', 'green', 'orange']}, textfont: {color: ['blue', 'green', 'orange']}},
]};

// 分别验证在线接口与离线内嵌载荷的显示、筛选和快速选叶。
async function check(offline) {
  // 构造最小页面元素、绘制计数和场景缓存，记录不必要的重绘。
  const elements = new Map();
  for (const [, id] of html.matchAll(/id="([^"]+)"/g)) {
    elements.set(id, {value: 'all', checked: true, hidden: true, style: {}, textContent: '', innerHTML: '',
      handlers: {}, on(event, fn) { this.handlers[event] = fn; },
      querySelector() { return {}; }, querySelectorAll() { return []; }});
  }
  elements.get('chkPoints').checked = false;
  elements.get('isolateLeaf').checked = false;
  elements.get('chkInferred').checked = false;
  const plots = new Map();
  const reactCalls = {plot:0,featurePlot:0};
  let restyleCalls=0;
  let fetchCount = 0;
  const catalog = {p1: [1, 2, 3], p2: [1, 2, 3]};
  const bootstrap = {offline, catalog, initial_plant: 'p1', initial_leaf: null,
    initial_color_by: 'kmeans', has_classification: true,
    classification_metadata: {pose_method:'kmeans',has_lda:true, unmatched_leaves:[{plant_id:'p1',leaf_id:2}],
      primary_model: {height_weight: 1.0, far_height_diff_weight: 1.0}}, payload};
  const context = vm.createContext({
    console, URLSearchParams, Number, Map, Set, requestAnimationFrame:fn=>setTimeout(fn,0),
    document: {getElementById: id => elements.get(id)},
    location: {search: '', href: ''}, history: {replaceState() {}},
    Plotly: {
      react: async (id,data,layout)=>{reactCalls[id]++;plots.set(id,data);elements.get(id).layout=layout;},
      update: async function(id,data,layout){
        elements.get(id).layout.title.text=layout['title.text'];
        await this.restyle(id,data);
      },
      restyle: async (id,updates,indices)=>{
        restyleCalls++;
        const data=plots.get(id), selected=indices||data.map((_,i)=>i);
        for(const [key,values] of Object.entries(updates)){
          selected.forEach((idx,j)=>{
            const parts=key.split('.');let target=data[idx];
            for(const part of parts.slice(0,-1))target=target[part]??={};
            target[parts.at(-1)]=Array.isArray(values)?values[j]:values;
          });
        }
        // 模拟渲染过程中触发点击回调，检查重入保护。
        if(id==='featurePlot'&&elements.get(id).handlers.plotly_click){
          elements.get(id).handlers.plotly_click({points:[{customdata:1}]});
        }
        if(id==='plot'&&elements.get(id).handlers.plotly_click){
          elements.get(id).handlers.plotly_click({points:[{data:{meta:{leaf_id:1}}}]});
        }
      },relayout() {},downloadImage() {}
    },
    fetch: async url => {
      fetchCount++;
      return {ok: true, json: async () => url === '/api/catalog' ? bootstrap : payload};
    },
  });
  vm.runInContext(script.replace('__BOOTSTRAP_JSON__', offline ? JSON.stringify(bootstrap) : 'null')
    .replace(/boot\(\);\s*$/, 'globalThis.ready = boot();'), context);
  await context.ready;
  const surfaces = () => plots.get('plot').filter(t => t.type === 'mesh3d' && t.visible!==false);
  const plotTitle = () => elements.get('plot').layout.title.text;
  assert.equal(plotTitle(),'p1 · 整株');
  assert.equal(surfaces().length, 3);
  assert.match(elements.get('modelNote').textContent, /1\.00/);
  assert.equal(elements.get('indexCard').hidden, false);
  assert.match(elements.get('plantIndexInfo').innerHTML, /77\.4/);
  assert.match(elements.get('leafList').innerHTML, /相对高度/);
  assert.match(elements.get('leafList').innerHTML, /远端高差/);
  assert.match(elements.get('leafList').innerHTML, /符合度 I_L/);
  const reference=plots.get('featurePlot').find(t=>t.name==='叶位参考角');
  assert.deepEqual(Array.from(reference.x),[36,24]);
  assert.deepEqual(Array.from(reference.customdata),[2,1]);
  assert.equal(reference.marker.size,7);
  assert.match(elements.get('featureNote').textContent,/参考角/);

  await vm.runInContext('state.leaf=2; render()', context);
  assert.equal(surfaces().length, 3); // 选叶保留整株背景和网格缓冲。
  assert.equal(reactCalls.plot,1);
  assert.equal(reactCalls.featurePlot,1);
  assert.equal(vm.runInContext('state.leaf',context),2);
  elements.get('isolateLeaf').checked=true;
  await vm.runInContext('render()',context);
  assert.equal(surfaces().length,1);
  assert.equal(surfaces()[0].meta.leaf_id,2);
  assert.equal(plotTitle(),'p1 · L2');
  assert.equal(reactCalls.plot,1);
  elements.get('isolateLeaf').checked=false;
  assert.match(elements.get('selectionInfo').innerHTML, /相对着生高度/);
  assert.match(elements.get('selectionInfo').innerHTML, /远端高差/);
  assert.match(elements.get('selectionInfo').innerHTML, /单叶符合度 I_L/);
  assert.match(elements.get('selectionInfo').innerHTML, /K-means 整株留出.*舒展/);
  assert.match(elements.get('selectionInfo').innerHTML, /两种留出预测均与人工标注不同/);
  assert.match(elements.get('selectionInfo').innerHTML, /46\.0% \/ 31\.5%/);
  assert.match(elements.get('selectionInfo').innerHTML, /最长中脉缺口占比.*12\.0%/);
  assert.match(elements.get('plantIndexInfo').innerHTML, /1–4.*53\.5% \/ 93\.0%/);
  assert.match(elements.get('angleSummary').innerHTML,/L2 估计角.*45\.0°.*参考角.*36\.0°.*偏差.*\+9\.0°.*角度得分.*80\.0/);
  assert.equal(reference.marker.size,7);
  const marker=plots.get('plot').find(t=>t.name==='当前叶片');
  assert.deepEqual(Array.from(marker.x),[1]);
  elements.get('featurePlot').handlers.plotly_click({points:[{customdata:reference.customdata[1]}]});
  await vm.runInContext('render()',context);
  assert.match(elements.get('angleSummary').innerHTML,/偏差.*-4\.0°/);
  assert.doesNotMatch(elements.get('selectionInfo').innerHTML,/人工标注对照/);

  elements.get('classFilter').value = 'drooping';
  await elements.get('classFilter').onchange();
  assert.equal(vm.runInContext('state.leaf', context),null);
  assert.equal(elements.get('angleSummary').innerHTML,'');
  assert.doesNotMatch(elements.get('leafSel').innerHTML,/L1|L2/);
  assert.equal(plotTitle(),'p1 · L3');
  assert.equal(surfaces()[0].meta.leaf_id, 3);
  assert.equal(surfaces().length, 1);
  assert.ok(!plots.get('featurePlot').some(t=>t.name==='叶位参考角'));
  await vm.runInContext('selectLeaf(3)',context);
  assert.equal(elements.get('angleSummary').innerHTML,'');
  elements.get('isolateLeaf').checked=true;
  elements.get('reviewFilter').value='gap';
  await elements.get('reviewFilter').onchange();
  assert.equal(plotTitle(),'p1 · 没有匹配的叶片');
  assert.equal(surfaces().length,0);
  assert.equal(vm.runInContext('state.leaf', context),null);
  elements.get('isolateLeaf').checked=false;

  await elements.get('resetFilters').onclick();
  assert.equal(plotTitle(),'p1 · 整株');
  assert.equal(surfaces().length, 3);
  assert.equal(elements.get('classFilter').value, 'all');
  assert.equal(vm.runInContext('state.leaf', context), null);
  for (const [filter, id] of [['gap',2],['area',3],['disagree',1],['lopo',3],['switch',2]]) {
    elements.get('reviewFilter').value=filter;
    await vm.runInContext('render()',context);
    assert.equal(surfaces().length,1);
    assert.equal(surfaces()[0].meta.leaf_id,id);
  }
  elements.get('resetFilters').onclick();
  assert.equal(elements.get('reviewFilter').value,'all');
  elements.get('colorBySel').value='lda';
  await elements.get('colorBySel').onchange();
  assert.equal(surfaces()[0].color,'#1b9e77');
  assert.match(elements.get('summary').innerHTML,/舒展 2/);
  assert.match(elements.get('plantIndexInfo').innerHTML,/77\.4/);
  assert.match(elements.get('modelNote').textContent,/K-means/);
  elements.get('colorBySel').value='region';
  await elements.get('colorBySel').onchange();
  assert.equal(surfaces().length, 3);
  assert.deepEqual(Array.from(surfaces()[0].facecolor), ['#abcdef']);
  assert.ok(!('group' in surfaces()[0]));
  assert.ok(!('region_facecolors' in surfaces()[0]));
  elements.get('chkInferred').checked=true;
  await vm.runInContext('render()',context);
  assert.equal(surfaces().length,6);
  elements.get('chkInferred').checked=false;
  await vm.runInContext('render()',context);
  assert.equal(surfaces().length,3);
  assert.equal(fetchCount, offline ? 0 : 2);
  // 一百次快速选叶应合并处理，并保持已有网格引用。
  const before=reactCalls.plot;
  const geometry=surfaces()[0].x;
  await vm.runInContext('Promise.all(Array.from({length:100},(_,i)=>selectLeaf(i%3+1)))',context);
  assert.equal(reactCalls.plot,before);
  assert.equal(surfaces()[0].x,geometry);
  assert.ok(restyleCalls<100,'Rapid clicks must coalesce rather than queue 100 mesh draws');

  if (offline) {
    await vm.runInContext('selectPlant("p2",3)', context);
    assert.match(context.location.href, /^plant_p2\.html\?.*leaf=3/);
  }
}

// 两种运行方式都通过才判定前端逻辑检查成功。
(async () => {
  await check(false);
  await check(true);
  console.log('PASS: stable geometry, coalesced rapid selection, reentrant click guard, live/offline parity, filters and offline navigation.');
})().catch(error => { console.error(error); process.exitCode = 1; });
