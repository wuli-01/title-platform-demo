/* 纯前端复现：text_only 模型（char 2-4 gram TF-IDF + 逻辑回归）+ 风格偏离诊断 + 改稿清单
   与仓库 src/model.py / src/diagnostics.py 逻辑一致，输出与 Python 版一致。 */
(function (global) {
  "use strict";

  const PUNCT = new Set(Array.from("，。！？；：、（）【】《》“”‘’…—～·|/\\#@!?,.:;()[]\"'~"));
  const ORAL_WORDS = ["谁懂", "家人们", "姐妹", "救命", "绝了", "真的会", "我服了", "笑死", "太", "居然", "竟然", "好家伙", "吧", "呀", "啦", "哦", "嘛", "呢", "姐妹们", "宝子", "蹲", "冲", "踩雷", "安利", "实测", "亲测", "分享"];
  const FIRST_PERSON = ["我", "咱", "我们", "你们", "你", "自己"];
  const SUSPENSE_WORDS = ["背后", "真相", "原来", "为什么", "这届", "刚刚", "突发", "重磅", "官宣", "注意", "提醒", "深度", "复盘", "解读", "始末", "内幕", "了解一下", "没想到", "定了", "正式", "首次", "如何", "到底"];
  const HASHTAG_RE = /#[^#\s]{1,40}#/g;
  const REWRITE_TEMPLATE = {
    "公众号": "套用句式：【完整事实】+ 一个信息落点（为什么 / 背后 / 如何 / 有何不同？）",
    "微博": "套用句式：#事件名# + 一句话说清事实（直给、不绕弯，21–27 字）",
    "小红书": "套用句式：口语开头（谁懂啊 / 救命 / 姐妹们）+ 第一人称感受 + 1 个 emoji（11–19 字）"
  };

  function cp(s) { return Array.from(s); }
  function cpLen(s) { return cp(s).length; }
  function isEmoji(ch) {
    const code = ch.codePointAt(0);
    if ((code >= 0x1F300 && code <= 0x1FAFF) || (code >= 0x2600 && code <= 0x27BF) || (code >= 0xFE00 && code <= 0xFE0F)) return true;
    try { return /^\p{So}$/u.test(ch); } catch (e) { return false; }
  }
  function countOcc(t, w) {
    if (!w) return 0;
    let c = 0, i = 0;
    while ((i = t.indexOf(w, i)) !== -1) { c++; i += w.length; }
    return c;
  }
  function fmt(x) {
    return Math.abs(x - Math.round(x)) < 0.05 ? String(Math.round(x)) : x.toFixed(1);
  }

  function structuralFeatures(title) {
    let t = (title === null || title === undefined) ? "" : String(title).trim();
    const chars = cp(t);
    const n = chars.length;
    let emoji_cnt = 0, punct_cnt = 0;
    for (const ch of chars) {
      if (isEmoji(ch)) emoji_cnt++;
      if (PUNCT.has(ch)) punct_cnt++;
    }
    const hashtags = t.match(HASHTAG_RE) || [];
    let hashLen = 0;
    for (const h of hashtags) hashLen += cpLen(h);
    const oral_cnt = ORAL_WORDS.reduce((a, w) => a + countOcc(t, w), 0);
    const first_person_cnt = FIRST_PERSON.reduce((a, w) => a + countOcc(t, w), 0);
    const suspense_cnt = SUSPENSE_WORDS.reduce((a, w) => a + countOcc(t, w), 0);
    return {
      char_len: n,
      hashtag_cnt: hashtags.length,
      has_hashtag: hashtags.length > 0 ? 1 : 0,
      hashtag_ratio: n ? hashLen / n : 0,
      emoji_cnt: emoji_cnt,
      has_emoji: emoji_cnt > 0 ? 1 : 0,
      oral_cnt: oral_cnt,
      first_person_cnt: first_person_cnt,
      suspense_cnt: suspense_cnt,
      punct_cnt: punct_cnt
    };
  }

  function buildIndex(M) {
    if (!M._idx) {
      const idx = Object.create(null);
      for (let i = 0; i < M.vocab.length; i++) idx[M.vocab[i]] = i;
      M._idx = idx;
    }
    return M._idx;
  }

  function classify(title, M) {
    const text = (title === null || title === undefined) ? "" : String(title).trim();
    const feats = structuralFeatures(text);
    const idx = buildIndex(M);
    const K = M.vocab.length;
    const t = text.toLowerCase();
    const chars = cp(t);
    const L = chars.length;
    const counts = new Map();
    for (let n = 2; n <= 4; n++) {
      for (let i = 0; i + n <= L; i++) {
        const g = chars.slice(i, i + n).join("");
        const j = idx[g];
        if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1);
      }
    }
    // tfidf
    const v = new Float64Array(K);
    let norm2 = 0;
    for (const [j, c] of counts) {
      const val = (1 + Math.log(c)) * M.idf[j];
      v[j] = val;
      norm2 += val * val;
    }
    const nrm = Math.sqrt(norm2);
    if (nrm > 0) for (let j = 0; j < K; j++) v[j] /= nrm;

    // decision + softmax
    const z = [];
    for (let c = 0; c < M.classes.length; c++) {
      let s = M.intercept[c];
      const w = M.coef[c];
      // iterate only over non-zero features
      for (const [j] of counts) s += w[j] * v[j];
      z.push(s);
    }
    const zmax = Math.max.apply(null, z);
    const ex = z.map(x => Math.exp(x - zmax));
    const sum = ex.reduce((a, b) => a + b, 0);
    const pcls = ex.map(x => x / sum);

    const pmap = {};
    M.labels.forEach(p => { pmap[p] = 0; });
    M.classes.forEach((c, i) => { if (pmap.hasOwnProperty(c)) pmap[c] = pcls[i]; });
    let predicted = M.labels[0];
    for (const p of M.labels) if (pmap[p] > pmap[predicted]) predicted = p;
    const confidence = pmap[predicted];
    const tau = M.tau;

    const fit_notes = styleGaps(feats, predicted, M.stats);
    const guides = {};
    const evidence = [];
    const clsIdx = M.classes.indexOf(predicted);
    if (clsIdx >= 0) {
      const w = M.coef[clsIdx];
      for (const [j, c] of counts) {
        const frag = M.vocab[j];
        if (cp(frag).length < 2) continue;
        if (!/[0-9A-Za-z一-鿿]/.test(frag)) continue;
        const contrib = v[j] * w[j];
        if (contrib > 0) evidence.push({ frag: frag, score: contrib });
      }
      evidence.sort((a, b) => b.score - a.score);
    }
    for (const p of M.labels) {
      if (p === predicted) continue;
      guides[p] = rewriteGuide(feats, p, M.stats);
    }
    return {
      title: text,
      predicted: predicted,
      confidence: confidence,
      needs_review: confidence < tau,
      threshold: tau,
      proba: pmap,
      features: feats,
      fit_notes: fit_notes.length ? fit_notes : ["与该类训练样本的常见写法基本吻合"],
      guides: guides,
      evidence: evidence.slice(0, 6).map(e => e.frag),
      fallback_fragments: (M.top_fragments && M.top_fragments[predicted]) || []
    };
  }

  function styleGaps(feats, platform, stats) {
    const st = stats[platform];
    if (!st) return [];
    const gaps = [];
    const n = feats.char_len;
    const q25 = st.char_len_q25, q75 = st.char_len_q75;
    if (n > q75) gaps.push("太长了：" + n + " 字，" + platform + " 样本上四分位是 " + fmt(q75) + " 字");
    else if (n < q25) gaps.push("偏短：" + n + " 字，" + platform + " 样本下四分位是 " + fmt(q25) + " 字");

    const hr = st.hashtag_rate;
    if (hr >= 0.5 && !feats.has_hashtag) gaps.push("没带 #话题#（" + platform + " 训练集 " + Math.round(hr * 100) + "% 带话题）");
    else if (hr <= 0.1 && feats.has_hashtag) gaps.push("带了 #话题#，" + platform + " 训练集仅 " + Math.round(hr * 100) + "% 这么写");

    const er = st.emoji_rate;
    if (er >= 0.3 && !feats.has_emoji) gaps.push("没带 emoji（" + platform + " 训练集 " + Math.round(er * 100) + "% 带表情）");
    else if (er <= 0.05 && feats.has_emoji) gaps.push("带 emoji，" + platform + " 训练集仅 " + Math.round(er * 100) + "% 这么写");

    if (st.oral_mean >= 1.0 && feats.oral_cnt === 0) gaps.push("口气不像" + platform + "：没有口语/互动词（训练集平均 " + st.oral_mean + " 个）");
    if (st.suspense_mean >= 0.8 && feats.suspense_cnt === 0) gaps.push("缺悬念或信息落点词（" + platform + " 训练集平均 " + st.suspense_mean + " 个）");
    if (st.suspense_mean <= 0.15 && feats.suspense_cnt >= 2) gaps.push("悬念词偏多，" + platform + " 写法更直给");
    if (st.first_person_mean <= 0.1 && feats.first_person_cnt >= 1) gaps.push("第一人称偏多，" + platform + " 训练集较少用「我/你」对话感");
    return gaps;
  }

  function rewriteGuide(f, target, stats) {
    const st = stats[target];
    const steps = [];
    if (!st) return { steps: steps, template: REWRITE_TEMPLATE[target] || "" };
    const n = f.char_len;
    const q25 = st.char_len_q25, q75 = st.char_len_q75, med = st.char_len_median;
    let act;
    if (n > q75) act = "删掉修饰词，缩到 " + fmt(q75) + " 字以内";
    else if (n < q25) act = "补一句事实（谁、做了什么、结果如何），拉到 " + fmt(q25) + " 字以上";
    else act = "合适，不用改";
    steps.push({ "项目": "字数", "现在": n + " 字", "平台常见": fmt(q25) + "–" + fmt(q75) + " 字（中位 " + fmt(med) + "）", "怎么改": act });

    const hr = st.hashtag_rate || 0;
    const has = !!f.has_hashtag;
    if (hr <= 0.05 && has) act = "删掉 #话题#";
    else if (hr >= 0.15 && !has) act = "可以加一个 #事件名# 话题（约 " + Math.round(hr * 100) + "% 的" + target + "标题带）";
    else if (hr >= 0.15 && has) act = "已经带了，不用改";
    else act = "不用加";
    steps.push({ "项目": "#话题#", "现在": has ? "带了" : "没带", "平台常见": Math.round(hr * 100) + "% 带", "怎么改": act });

    const er = st.emoji_rate || 0;
    const hasE = !!f.has_emoji;
    if (er <= 0.05 && hasE) act = "删掉 emoji";
    else if (er >= 0.15 && !hasE) act = "可以加 1 个贴题的 emoji（约 " + Math.round(er * 100) + "% 的" + target + "标题带）";
    else if (hasE) act = "已经带了，不用改";
    else act = "可加可不加";
    steps.push({ "项目": "emoji", "现在": hasE ? f.emoji_cnt + " 个" : "没带", "平台常见": Math.round(er * 100) + "% 带", "怎么改": act });

    const om = st.oral_mean || 0;
    if (om >= 0.08 && f.oral_cnt === 0) act = "偏正式：可以加个口语词（谁懂啊 / 真的 / 绝了）";
    else if (om < 0.08 && f.oral_cnt > 0) act = "少用口语词，改成书面说法";
    else act = "差不多，不用改";
    steps.push({ "项目": "口气（口语词）", "现在": f.oral_cnt + " 个口语词", "平台常见": "平均 " + fmt(om) + " 个", "怎么改": act });
    return { steps: steps, template: REWRITE_TEMPLATE[target] || "" };
  }

  const API = { classify, structuralFeatures, styleGaps, rewriteGuide };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  global.TitleClassifier = API;
})(typeof window !== "undefined" ? window : globalThis);
