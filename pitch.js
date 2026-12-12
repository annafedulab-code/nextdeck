/* 넥스트덱 A3 발표 분석
   - 영상: MediaPipe 얼굴(478점)·자세 인식, 기기 안에서만 처리, 영상 저장 안 함
   - 음성: Web Audio로 성량·음높이·쉼 측정(기기 안), 받아쓰기는 Chrome 음성 인식(구글 서버 전송)
   - 기준: 발표 스피치 평가표(음성 전달 30·태도·비언어 20·구성 20·청중 교감 10)를 참고하고
     NCA Competent Speaker 평가표의 전달 역량(4 구성, 6 음성 다양성, 7 발음·조음, 8 신체 표현)과 대응시킴
   - 수치 기준은 시연용 예시 */
(() => {
"use strict";
const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const FACE_M = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const POSE_M = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
const HK = "nextdeck-pitch-v2";
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
const S = { stream: null, face: null, pose: null, run: false, rec: false, ready: false, calDone: false, t0: 0, target: 60,
  vf: [], af: [], stt: [], cal: { yaw: [], pitch: [], db: [] }, base: { yaw: 0, pitch: 0, noise: -55 },
  ac: null, an: null, buf: new Float32Array(2048), sr: null, srOn: false, interim: "", sttErr: "",
  last: -1, n: 0, lastPose: null, prevW: null, lastAct: 0, liveF: [], aTimer: 0, ro: null };
let hist = []; try { hist = JSON.parse(localStorage.getItem(HK)) || []; } catch (e) {}

const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const cl = (v, a, b) => Math.max(a, Math.min(b, v));
const lin = (x, a, b) => cl((x - a) / (b - a), 0, 1);
const band = (x, lo, hi, soft) => x < lo ? cl(1 - (lo - x) / soft, 0, 1) : x > hi ? cl(1 - (x - hi) / soft, 0, 1) : 1;
const mean = a => a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0;
const sd = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
const med = a => { if (!a.length) return 0; const b = [...a].sort((x, y) => x - y); return b[b.length >> 1]; };
const fmt = s => { s = Math.max(0, Math.round(s)); return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`; };
const pct = x => Math.round(x * 100) + "%";
const ZN = { C: "가운데 청중", L: "왼쪽 청중", R: "오른쪽 청중", D: "원고 보는 중", X: "화면·다른 곳", N: "얼굴 인식 안 됨" };

const root = document.createElement("div");
root.innerHTML = `<h1 id="ph1">AI 발표 분석</h1>
<p class="sub" id="psub">발표 스피치 평가표와 NCA Competent Speaker 기준으로 음성 전달, 태도·비언어, 구성, 청중 교감을 측정함. 영상은 기기 안에서만 분석하고, 음성은 받아쓰기를 위해 구글 음성 인식으로 전송함.</p>
<div class="pgrid">
 <div class="stage"><video id="pv" playsinline muted></video><canvas id="pc"></canvas>
  <div class="hud"><span id="h-gaze">시선 대기</span><span id="h-exp">표정 대기</span><span id="h-hand">자세 대기</span><span id="h-time">00:00</span></div>
  <div class="idle" id="pidle"><b>카메라가 꺼져 있습니다</b><span>카메라·마이크 켜기를 누르면 브라우저가 권한을 묻습니다</span></div>
  <div class="cue" id="pcue"></div>
  <div class="judge" id="pjudge" hidden title="드래그해서 옮길 수 있음"><div class="jcard"><img src="img/judge_studio.png" alt="AI 심사위원" draggable="false"><span>AI 심사위원</span></div><div class="jbub" id="jbub">곧 질문을 시작합니다</div></div>
  <div class="vmode" id="pvmode" hidden>AI 비전모드</div>
  <div class="pload" id="pload" hidden><div class="spin"></div><b>AI 분석 중</b><ol id="psteps"><li>음성 인식 결과 정리</li><li>시선·표정·제스처 데이터 집계</li><li>평가표 기준 채점</li></ol></div>
 </div>
 <aside class="live" id="ppanel">
  <div class="btns"><button class="btn" type="button" id="p-cam">카메라·마이크 켜기</button>
  <button class="btn red" type="button" id="p-rec" disabled>발표 시작</button>
  <button class="btn ana" type="button" id="p-ana" disabled>분석 시작</button></div>
  <p class="hint" id="pstat" role="status">심사위원 3명이 앞에 앉아 있다고 생각하고 왼쪽·가운데·오른쪽을 골고루 보며 발표하세요. 카메라에서 1.5m쯤 떨어져 손이 보이면 제스처까지 측정됩니다.</p>
  <label for="pdur" class="hint">발표 목표 시간 (시간 배분 채점)</label>
  <select id="pdur"><option value="30">30초 (시연용)</option><option value="60" selected>1분</option><option value="180">3분</option><option value="300">5분</option><option value="420">7분</option><option value="600">10분</option></select>
  <div class="mgrid">
   <div class="m"><span>청중 시선</span><b id="m-gaze">–</b></div>
   <div class="m"><span>말속도</span><b id="m-rate">–</b></div>
   <div class="m"><span>억양 변화</span><b id="m-pitch">–</b></div>
   <div class="m"><span>군더더기(어·음)</span><b id="m-fill">–</b></div>
  </div>
  <div class="m"><span>목소리 크기</span><b id="m-vol">–</b><div class="trk"><div class="fill" id="f-vol" style="width:0"></div></div></div>
  <div class="tx" id="ptx" aria-live="polite">발표를 시작하면 인식된 말이 여기에 표시됩니다.</div>
 </aside>
 <aside class="live" id="qpanel" hidden>
  <div class="btns"><button class="btn" type="button" id="q-cam">카메라·마이크 켜기</button>
  <button class="btn red" type="button" id="q-start" disabled>모의 질의응답 시작</button>
  <button class="btn ana" type="button" id="q-next" disabled>답변 완료 · 다음 질문</button>
  <button class="btn ghost" type="button" id="q-end" disabled>심사 종료</button></div>
  <p class="hint" id="qstat" role="status">AI 심사위원이 작성한 IR덱과 발표 내용을 바탕으로 질문합니다. 질문을 들은 뒤 실제 심사장처럼 소리 내어 답하세요.</p>
  <label for="qn" class="hint">질문 수</label>
  <select id="qn"><option value="3" selected>3문항 (시연용)</option><option value="5">5문항</option></select>
  <div class="m"><span>진행</span><b id="q-prog">–</b></div>
  <div class="tx" id="qtx">답변하면 인식된 말이 여기에 표시됩니다.</div>
 </aside></div>
<section class="prep" id="prep" hidden></section><section class="prep" id="qrep" hidden></section>`;
const q = id => root.querySelector("#" + id);
const vid = q("pv"), cv = q("pc"), ctx = cv.getContext("2d");
const bCam = q("p-cam"), bRec = q("p-rec"), bAna = q("p-ana");
const stat = t => { q("pstat").textContent = t; q("qstat").textContent = t; };
const PSUB = q("psub").textContent;
const cue = (t, cls) => { const c = q("pcue"); c.style.display = t ? "block" : "none"; c.textContent = t; c.className = "cue" + (cls ? " " + cls : ""); };
const recT = () => { const t = (performance.now() - S.t0) / 1000; if (t >= 2 && !S.calDone) finishCal(); return t; };

/* 카메라·마이크 */
async function cam() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { stat("이 화면에서는 카메라·마이크를 쓸 수 없음. PC의 Chrome에서 실행 파일로 열거나 https 주소로 열 것."); return; }
  bCam.disabled = true;
  try {
    stat("카메라·마이크 권한 요청 중…");
    S.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false } });
    vid.srcObject = S.stream; await vid.play(); q("pidle").hidden = true;
    S.ac = new (window.AudioContext || window.webkitAudioContext)();
    const src = S.ac.createMediaStreamSource(S.stream); S.an = S.ac.createAnalyser(); S.an.fftSize = 2048; src.connect(S.an);
    S.aTimer = setInterval(audioTick, 50);
    if (!S.face) {
      stat("AI 얼굴·자세 인식 모델 불러오는 중… (처음 한 번, 약 10MB)");
      const v = await import(MP + "/vision_bundle.mjs");
      const fs = await v.FilesetResolver.forVisionTasks(MP + "/wasm");
      const mk = async (Task, model, extra) => { const o = d => ({ baseOptions: { modelAssetPath: model, delegate: d }, runningMode: "VIDEO", ...extra }); try { return await Task.createFromOptions(fs, o("GPU")); } catch (e) { return await Task.createFromOptions(fs, o("CPU")); } };
      S.face = await mk(v.FaceLandmarker, FACE_M, { numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true });
      try { S.pose = await mk(v.PoseLandmarker, POSE_M, { numPoses: 1 }); } catch (e) { S.pose = null; }
    }
    S.run = true; loop();
    bRec.disabled = false; bCam.textContent = "카메라·마이크 끄기"; bCam.disabled = false; q("q-cam").textContent = "카메라·마이크 끄기"; q("q-start").disabled = !!QA.phase;
    stat(SR ? "준비 완료. 발표 시작을 누르고, 처음 2초는 정면을 보고 조용히 기다리세요." : "준비 완료. 이 브라우저는 음성 받아쓰기를 지원하지 않아 말속도·발음·구성 항목은 빠짐(Chrome 권장).");
  } catch (e) {
    bCam.disabled = false; stopCam();
    const n = e && e.name;
    stat(n === "NotAllowedError" ? "카메라·마이크 권한이 거부됨. 주소창 왼쪽 아이콘에서 카메라와 마이크를 허용한 뒤 다시 누를 것." : n === "NotFoundError" ? "카메라나 마이크를 찾지 못함." : "불러오기 실패: " + (e && e.message || e) + " (인터넷 연결 확인)");
  }
}
function stopCam() {
  if (S.rec) stopRec();
  S.run = false; clearInterval(S.aTimer); S.an = null;
  if (S.ac) { S.ac.close().catch(() => {}); S.ac = null; }
  if (S.stream) S.stream.getTracks().forEach(t => t.stop());
  S.stream = null; vid.srcObject = null;
  ctx.clearRect(0, 0, cv.width, cv.height); q("pidle").hidden = false; bRec.disabled = true; bCam.textContent = "카메라·마이크 켜기"; q("q-cam").textContent = "카메라·마이크 켜기"; q("q-start").disabled = true; if (QA.phase) qAbort();
  for (const id of ["h-gaze", "h-exp", "h-hand"]) q(id).className = "";
  q("h-gaze").textContent = "시선 대기"; q("h-exp").textContent = "표정 대기"; q("h-hand").textContent = "자세 대기";
}

/* 음성: 성량(dB), 유성음 여부, 기본 주파수(자기상관) */
function f0(b, sr) {
  const n = 1024, lo = Math.floor(sr / 400), hi = Math.min(Math.floor(sr / 75), n - 1);
  let best = 0, bl = 0;
  for (let l = lo; l <= hi; l++) {
    let c = 0, e1 = 0, e2 = 0;
    for (let i = 0; i < n - l; i++) { const x = b[i], y = b[i + l]; c += x * y; e1 += x * x; e2 += y * y; }
    const r = c / Math.sqrt(e1 * e2 + 1e-12); if (r > best) { best = r; bl = l; }
  }
  return best > .6 && bl > lo ? sr / bl : 0;
}
function audioTick() {
  if (!S.an) return;
  S.an.getFloatTimeDomainData(S.buf);
  let s = 0; for (let i = 0; i < S.buf.length; i++) s += S.buf[i] * S.buf[i];
  const db = 20 * Math.log10(Math.sqrt(s / S.buf.length) + 1e-9);
  const voiced = db > S.base.noise + 12;
  const f = voiced ? f0(S.buf, S.ac.sampleRate) : 0;
  const now = performance.now();
  if (f) S.liveF.push([now, f]); while (S.liveF.length && now - S.liveF[0][0] > 6000) S.liveF.shift();
  if (S.rec) { const t = recT(); if (t < 2) S.cal.db.push(db); else S.af.push({ t: t - 2, db, v: voiced ? 1 : 0, f }); }
  if (QA.phase === "cal") S.cal.db.push(db);
  if (QA.phase === "ans" && QA.cur) QA.cur.af.push({ t: (now - QA.cur.t0) / 1000, db, v: voiced ? 1 : 0 });
  const rel = cl((db - S.base.noise) / 40 * 100, 0, 100);
  q("m-vol").textContent = voiced ? "말하는 중" : "조용함"; q("f-vol").style.width = rel + "%";
  if (S.liveF.length > 20) { const m = med(S.liveF.map(x => x[1])); const st = S.liveF.map(x => 12 * Math.log2(x[1] / m)).filter(x => Math.abs(x) < 12); q("m-pitch").textContent = sd(st).toFixed(1) + "반음"; }
}
function finishCal() {
  S.calDone = true;
  if (S.cal.yaw.length) S.base.yaw = cl(med(S.cal.yaw), -20, 20);
  if (S.cal.pitch.length) S.base.pitch = cl(med(S.cal.pitch), -20, 20);
  if (S.cal.db.length) S.base.noise = cl(med(S.cal.db), -85, -35);
}

/* 받아쓰기: Chrome 음성 인식(ko-KR) */
function sttStart() {
  if (!SR) return;
  const r = new SR(); r.lang = "ko-KR"; r.continuous = true; r.interimResults = true; r.maxAlternatives = 1;
  r.onresult = e => {
    let it = "";
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const x = e.results[i];
      if (x.isFinal) S.sink.push({ t: Math.max(0, (performance.now() - S.sinkT0) / 1000), text: x[0].transcript.trim(), conf: x[0].confidence || 0 });
      else it += x[0].transcript;
    }
    S.interim = it; S.onStt();
  };
  r.onerror = e => { S.sttErr = e.error; if (e.error === "not-allowed" || e.error === "service-not-allowed") stat("음성 받아쓰기 권한이 막힘. 말속도·발음·구성 항목은 빠지고 나머지는 측정됨."); };
  r.onend = () => { if (S.srOn) { try { r.start(); } catch (e) {} } };
  try { r.start(); S.sr = r; S.srOn = true; } catch (e) { S.sttErr = "start"; }
}
function sttStop() { S.srOn = false; if (S.sr) { try { S.sr.stop(); } catch (e) {} } }
const FILL = /^(어+|음+|으+|에+|아+|저기|뭐랄까)$/;
function liveText() {
  const all = S.stt.map(x => x.text).join(" ");
  const shown = (all + " " + S.interim).trim();
  q("ptx").textContent = shown ? "…" + shown.slice(-140) : "듣는 중…";
  q("m-fill").textContent = all.split(/\s+/).filter(w => FILL.test(w)).length + "회";
  const t = (performance.now() - S.t0) / 1000 - 2;
  if (t > 5) {
    const win = Math.min(30, t), recent = S.stt.filter(x => x.t > t - win).map(x => x.text).join("") + S.interim;
    q("m-rate").textContent = Math.round((recent.match(/[가-힣]/g) || []).length / (win / 60)) + "음절/분";
  }
}

/* 영상: 얼굴 방향·표정, 어깨·손목 */
function feat(fr, pr, now, fresh) {
  const o = { face: 0, zone: "N", smile: 0, tension: 0, pose: 0, hand: 0, act: 0, tilt: 0, mx: 0, sw: 0, yaw: 0, pitch: 0 };
  if (fr && fr.faceLandmarks && fr.faceLandmarks.length) {
    const b = {}; for (const c of fr.faceBlendshapes[0].categories) b[c.categoryName] = c.score;
    const m = fr.facialTransformationMatrixes && fr.facialTransformationMatrixes[0] && fr.facialTransformationMatrixes[0].data;
    if (m) { o.yaw = Math.asin(cl(m[8], -1, 1)) * 57.3; o.pitch = Math.atan2(-m[9], m[10]) * 57.3; }
    o.face = 1; o.lm = fr.faceLandmarks[0];
    o.smile = (b.mouthSmileLeft + b.mouthSmileRight) / 2;
    o.tension = cl(((b.browDownLeft + b.browDownRight) / 2 * .35 + (b.mouthPressLeft + b.mouthPressRight) / 2 * .35 + (b.mouthRollLower + b.mouthRollUpper) / 2 * .15 + (b.eyeSquintLeft + b.eyeSquintRight) / 2 * .15) * 220, 0, 100);
    const down = (b.eyeLookDownLeft + b.eyeLookDownRight) / 2 > .45 || Math.abs(o.pitch - S.base.pitch) > 20;
    const dy = o.yaw - S.base.yaw;
    o.zone = down ? "D" : Math.abs(dy) > 40 ? "X" : dy > 12 ? "L" : dy < -12 ? "R" : "C";
  }
  const P = pr && pr.landmarks && pr.landmarks[0];
  if (P) {
    const a = P[11], c = P[12];
    if ((a.visibility ?? 1) > .5 && (c.visibility ?? 1) > .5) {
      o.pose = 1; o.sw = Math.hypot(a.x - c.x, a.y - c.y);
      const tl = Math.abs(Math.atan2(a.y - c.y, a.x - c.x) * 57.3); o.tilt = Math.min(tl, 180 - tl); o.mx = (a.x + c.x) / 2;
      const ws = [P[15], P[16]].filter(w => (w.visibility ?? 0) > .6 && w.y > 0 && w.y < .98);
      o.hand = ws.length ? 1 : 0; o.P = P;
      if (o.hand && fresh) {
        const cx = mean(ws.map(w => w.x)), cy = mean(ws.map(w => w.y));
        if (S.prevW && o.sw > 0) { const dt = (now - S.prevW.t) / 1000; S.lastAct = dt > 0 && Math.hypot(cx - S.prevW.x, cy - S.prevW.y) / o.sw / dt > .35 ? 1 : 0; }
        S.prevW = { t: now, x: cx, y: cy };
      }
      if (!o.hand) { S.prevW = null; S.lastAct = 0; }
      o.act = o.hand ? S.lastAct : 0;
    }
  }
  return o;
}
function draw(f) {
  if (cv.width !== vid.videoWidth) { cv.width = vid.videoWidth; cv.height = vid.videoHeight; }
  const W = cv.width, H = cv.height; ctx.clearRect(0, 0, W, H);
  if (f.P) {
    ctx.strokeStyle = "rgba(255,225,77,.85)"; ctx.lineWidth = 4;
    for (const [i, j] of [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16]]) {
      const a = f.P[i], b = f.P[j]; if ((a.visibility ?? 1) < .5 || (b.visibility ?? 1) < .5) continue;
      ctx.beginPath(); ctx.moveTo(a.x * W, a.y * H); ctx.lineTo(b.x * W, b.y * H); ctx.stroke();
    }
  }
  if (!f.face) return;
  const good = "LCR".includes(f.zone);
  ctx.fillStyle = good ? "rgba(61,220,132,.75)" : "rgba(255,90,78,.8)";
  for (let i = 0; i < 468; i += 2) { const p = f.lm[i]; ctx.fillRect(p.x * W - 1, p.y * H - 1, 2.4, 2.4); }
  ctx.fillStyle = "#ffe14d";
  for (let i = 468; i < f.lm.length; i++) { const p = f.lm[i]; ctx.beginPath(); ctx.arc(p.x * W, p.y * H, 2.6, 0, 7); ctx.fill(); }
}
function liveVision(f) {
  const g = q("h-gaze"), x = q("h-exp"), h = q("h-hand");
  g.textContent = ZN[f.zone]; g.className = "LCR".includes(f.zone) ? "good" : "bad";
  if (!f.face) { x.className = ""; x.textContent = "표정 대기"; }
  else { x.className = f.tension > 55 ? "bad" : "good"; x.textContent = f.smile > .35 ? "미소" : f.tension > 55 ? "긴장 신호" : "중립 표정"; }
  h.className = f.hand ? "good" : ""; h.textContent = !f.pose ? "자세 인식 대기" : f.hand ? (f.act ? "손동작 중" : "손 보임") : "손 안 보임";
  if (S.rec && S.vf.length) q("m-gaze").textContent = pct(S.vf.filter(v => "LCR".includes(v.zone)).length / S.vf.length);
  else q("m-gaze").textContent = ZN[f.zone];
}
function loop() {
  if (!S.run) return; requestAnimationFrame(loop);
  if (!S.face || vid.readyState < 2 || vid.currentTime === S.last) return;
  S.last = vid.currentTime;
  const now = performance.now(); let fr, pr = S.lastPose, fresh = false;
  try { fr = S.face.detectForVideo(vid, now); } catch (e) { return; }
  S.n++;
  if (S.pose && S.n % 2 === 0) { try { pr = S.pose.detectForVideo(vid, now + .1); S.lastPose = pr; fresh = true; } catch (e) {} }
  const f = feat(fr, pr, now, fresh);
  draw(f);
  if (S.rec) {
    const t = recT();
    if (t < 2) { if (f.face) { S.cal.yaw.push(f.yaw); S.cal.pitch.push(f.pitch); } cue("잠깐! 정면을 보고 2초간 조용히 기다리세요"); }
    else {
      if (t < 4.5) cue("지금 바로 시작하세요!", "go"); else if (q("pcue").style.display === "block") cue("");
      S.vf.push({ t: t - 2, face: f.face, zone: f.zone, smile: f.smile, tension: f.tension, pose: f.pose, hand: f.hand, act: f.act, tilt: f.tilt, mx: f.mx, sw: f.sw });
      const left = S.target - (t - 2), ht = q("h-time");
      ht.textContent = left >= 0 ? "남은 시간 " + fmt(left) : "시간 초과 +" + fmt(-left);
      ht.className = left >= 0 ? "rec" : "bad";
    }
  }
  if (QA.phase === "cal" && f.face) { S.cal.yaw.push(f.yaw); S.cal.pitch.push(f.pitch); }
  if (QA.phase === "ans" && QA.cur) QA.cur.vf.push({ t: (now - QA.cur.t0) / 1000, face: f.face, zone: f.zone });
  liveVision(f);
}

/* 발표 시작·종료·분석 */
function startRec() {
  S.target = +q("pdur").value; S.vf = []; S.af = []; S.stt = []; S.interim = ""; S.sttErr = "";
  S.cal = { yaw: [], pitch: [], db: [] }; S.calDone = false; S.base = { yaw: 0, pitch: 0, noise: -55 };
  S.t0 = performance.now(); S.rec = true; S.ready = false; bAna.disabled = true; bAna.classList.remove("go");
  q("ptx").textContent = "듣는 중…"; q("m-fill").textContent = "0회"; q("m-rate").textContent = "–";
  S.sink = S.stt; S.sinkT0 = S.t0 + 2000; S.onStt = liveText; sttStart();
  q("pvmode").hidden = false; bRec.textContent = "발표 종료"; stat("측정 중. 발표를 마치면 발표 종료를 누르세요.");
}
function stopRec() {
  S.rec = false; sttStop(); cue(""); q("pvmode").hidden = true;
  const ht = q("h-time"); ht.className = ""; ht.textContent = "00:00";
  bRec.textContent = "발표 시작";
  if (S.vf.length < 40 || S.af.length < 100) { stat("측정 시간이 너무 짧음. 10초 이상 발표한 뒤 종료할 것."); return; }
  S.ready = true; bAna.disabled = false; bAna.classList.add("go");
  stat("측정 완료. 분석 시작을 누르세요.");
}
async function runAnalysis() {
  if (!S.ready) { stat("먼저 발표 시작 → 발표 종료로 측정을 마칠 것."); return; }
  bAna.disabled = true;
  await loading(["음성 인식 결과 정리", "시선·표정·제스처 데이터 집계", "평가표 기준 채점"]);
  bAna.disabled = false;
  report(analyze());
}

function runs(arr, test, dtMin) {
  const out = []; let st = null, lastT = 0;
  for (const x of arr) { if (test(x)) { if (st === null) st = x.t; lastT = x.t; } else if (st !== null) { if (lastT - st >= dtMin) out.push([st, lastT]); st = null; } }
  if (st !== null && lastT - st >= dtMin) out.push([st, lastT]);
  return out;
}
function analyze() {
  const vf = S.vf, af = S.af, D = Math.max(vf.length ? vf[vf.length - 1].t : 0, af.length ? af[af.length - 1].t : 0, 1);
  const min = D / 60, noise = S.base.noise;
  /* 음성 */
  const V = af.filter(a => a.v), vdb = V.map(a => a.db);
  const snr = V.length ? mean(vdb) - noise : 0, loudSd = sd(vdb);
  const fs = V.map(a => a.f).filter(Boolean), fm = med(fs);
  const stSd = fs.length > 20 ? sd(fs.map(f => 12 * Math.log2(f / fm)).filter(x => Math.abs(x) < 12)) : 0;
  const segs = []; { let st = null, lt = 0; for (const a of af) { if (a.v) { if (st === null) st = a.t; lt = a.t; } else if (st !== null && a.t - lt > .25) { segs.push([st, lt]); st = null; } } if (st !== null) segs.push([st, lt]); }
  let mp = 0, lp = 0; for (let i = 1; i < segs.length; i++) { const g = segs[i][0] - segs[i - 1][1]; if (g >= 3) lp++; else if (g >= .3) mp++; }
  const ppm = mp / min;
  const drops = segs.filter(s => s[1] - s[0] >= .6).map(s => { const all = af.filter(a => a.t >= s[0] && a.t <= s[1] && a.v).map(a => a.db), end = af.filter(a => a.t >= s[1] - .3 && a.t <= s[1] && a.v).map(a => a.db); return end.length && all.length ? mean(all) - mean(end) : 0; });
  const endDrop = drops.length ? mean(drops) : null;
  const first = V.filter(a => a.t < D / 3).map(a => a.db), lastp = V.filter(a => a.t > D * 2 / 3).map(a => a.db);
  const sustain = first.length && lastp.length ? mean(first) - mean(lastp) : 0;
  /* 받아쓰기 */
  const text = S.stt.map(x => x.text).join(" ").trim(), syl = (text.match(/[가-힣]/g) || []).length, hasStt = syl >= 20;
  const rate = hasStt ? syl / min : null;
  const confs = S.stt.map(x => x.conf).filter(c => c > 0), conf = confs.length ? mean(confs) : null;
  const words = text.split(/\s+/).filter(Boolean), fills = words.filter(w => FILL.test(w)).length, fpm = hasStt ? fills / min : null;
  const ques = words.filter(w => /(까요|습니까|니까|나요|가요|을까|죠)$/.test(w)).length, you = (text.match(/여러분/g) || []).length;
  const CONN = ["첫째", "둘째", "셋째", "먼저", "다음으로", "그래서", "따라서", "왜냐하면", "예를 들어", "결론적으로", "정리하면", "마지막으로", "반면", "그 결과", "이를 위해"];
  const conn = CONN.filter(c => text.includes(c));
  const open = S.stt.filter(x => x.t <= 35).map(x => x.text).join(" "), close = text.slice(Math.floor(text.length * .8));
  /* 시선·표정·자세 */
  const n = vf.length || 1, z = { L: 0, C: 0, R: 0, D: 0, X: 0, N: 0 }; for (const v of vf) z[v.zone]++;
  const aud = (z.L + z.C + z.R) / n, down = z.D / n, away = (z.X + z.N) / n;
  const audT = z.L + z.C + z.R, ent = audT ? -["L", "C", "R"].map(k => z[k] / audT).filter(p => p > 0).reduce((s, p) => s + p * Math.log(p), 0) / Math.log(3) : 0;
  const F = vf.filter(v => v.face), smileR = mean(F.map(v => v.smile > .35 ? 1 : 0)), smileSd = sd(F.map(v => v.smile)), ten = mean(F.map(v => v.tension));
  const PF = vf.filter(v => v.pose), handR = PF.length ? mean(PF.map(v => v.hand)) : 0, HF = PF.filter(v => v.hand), actR = HF.length ? mean(HF.map(v => v.act)) : 0;
  const tiltM = PF.length ? mean(PF.map(v => v.tilt)) : 0, sway = PF.length ? sd(PF.map(v => v.mx)) / (mean(PF.map(v => v.sw)) || 1) : 0;
  const offRuns = runs(vf, v => !"LCR".includes(v.zone), 2);
  /* 항목 채점: r(0~1) × 배점, r=null이면 측정 불가로 제외 */
  const it = [];
  const comb = (...p) => { const a = p.filter(x => x[0] != null); return a.length ? a.reduce((s, x) => s + x[0] * x[1], 0) / a.reduce((s, x) => s + x[1], 0) : null; };
  const add = (area, name, nca, max, r, val, why, hint) => it.push({ area, name, nca, max, r: r == null ? null : cl(r, 0, 1), val, why, hint });
  const rEnd = endDrop == null ? null : lin(endDrop, 12, 4), rConf = conf == null ? null : lin(conf, .6, .9);
  add("음성 전달", "발음 정확성", "NCA 7 발음·조음", 6, comb([rConf, .6], [rEnd, .4]),
    `인식 신뢰도 ${conf == null ? "–" : pct(conf)} · 말끝 음량 저하 ${endDrop == null ? "–" : endDrop.toFixed(1) + "dB"}`,
    rEnd != null && rEnd < .6 ? "문장 끝에서 소리가 급격히 작아져 어미·받침이 뭉개질 수 있음" : rConf != null && rConf < .6 ? "음성 인식기가 알아듣기 어려워한 문장이 많음" : "말끝까지 또렷하게 전달됨",
    "문장 끝 어미(~입니다, ~했습니다)까지 같은 크기로 발음하고, 받침 있는 핵심 단어는 한 박자 천천히 말하기");
  add("음성 전달", "발성·성량", "NCA 6 음성 다양성(강도)", 6, V.length ? lin(snr, 10, 25) : 0,
    `주변 소음 대비 ${snr.toFixed(0)}dB`, snr < 18 ? "목소리가 주변 소음에 비해 충분히 크지 않음" : "힘 있게 소리가 나옴",
    "배에 힘을 주고 맨 뒷줄 심사위원에게 보낸다는 느낌으로 소리 내기 (마이크 거리에 따라 수치가 달라짐)");
  const rRate = rate == null ? null : band(rate, 250, 350, 100), rPause = lin(ppm, 2, 8) * lin(lp, 3, 0);
  add("음성 전달", "속도와 쉼", "NCA 6 음성 다양성(속도)", 6, comb([rRate, .6], [rPause, .4]),
    `${rate == null ? "말속도 측정 불가" : Math.round(rate) + "음절/분"} · 의미 단위 쉼 분당 ${ppm.toFixed(0)}회 · 3초 이상 멈춤 ${lp}회`,
    rate != null && rate > 350 ? "말이 빨라 핵심 내용이 묻힐 수 있음 (참고 범위 250~350음절/분)" : rate != null && rate < 250 ? "말이 느려 긴장감이 떨어질 수 있음 (참고 범위 250~350음절/분)" : lp ? "3초 넘게 말이 끊긴 구간이 있음" : ppm < 4 ? "의미 단위마다 쉬는 구간이 적음" : "속도와 쉼이 적절함",
    "수치·결론 같은 핵심 문장 앞에서 0.5초 쉬고, 문장 하나에 한 가지 내용만 담기");
  add("음성 전달", "강약·억양", "NCA 6 음성 다양성(음높이·강도)", 6, fs.length > 20 ? .6 * lin(stSd, 1, 3) + .4 * lin(loudSd, 2, 5) : null,
    `음높이 변화 ${stSd.toFixed(1)}반음 · 크기 변화 ${loudSd.toFixed(1)}dB`, stSd < 2 ? "음높이 변화가 작아 단조롭게 들림" : "강조할 때 높낮이 변화가 있음",
    "숫자, 고객 문제, 핵심 메시지 단어에서 음을 올리고 크게 말해 강조점 만들기");
  const rFill = fpm == null ? null : lin(fpm, 10, 2), rSus = lin(sustain, 10, 3);
  add("음성 전달", "목소리 안정감", "NCA 6·7 음성·조음", 6, comb([rFill, .6], [rSus, .4]),
    `군더더기 ${fpm == null ? "–" : fills + "회(분당 " + fpm.toFixed(1) + ")"} · 후반부 음량 변화 ${sustain >= 0 ? "-" : "+"}${Math.abs(sustain).toFixed(1)}dB`,
    rFill != null && rFill < .6 ? "'어', '음' 같은 군더더기가 자주 들어감" : rSus < .6 ? "발표 후반으로 갈수록 목소리가 작아짐" : "끝까지 안정적임",
    "군더더기가 나오려는 순간 말을 멈추고 숨 쉬기, 마지막 1분을 따로 반복 연습하기");
  add("태도·비언어", "시선", "NCA 8 신체 표현(아이컨택)", 5, .7 * lin(aud, .5, .85) + .3 * lin(ent, .3, .8),
    `청중 응시 ${pct(aud)} · 원고 ${pct(down)} · 화면·다른 곳 ${pct(away)} · 좌우 분산 ${Math.round(ent * 100)}점`,
    down > .2 ? "원고를 내려다보는 시간이 김" : ent < .5 ? "한쪽 방향만 바라보고 다른 심사위원과 눈을 덜 맞춤" : away > .2 ? "청중이 아닌 화면·다른 곳을 보는 시간이 김" : "청중을 골고루 바라봄",
    "문장 하나를 심사위원 한 명에게 말하고, 다음 문장은 다른 심사위원에게 옮겨 가기");
  add("태도·비언어", "표정", "NCA 8 신체 표현(표정)", 5, F.length ? .4 * band(smileR * 100, 10, 45, 15) + .3 * lin(smileSd, .03, .1) + .3 * lin(ten, 60, 30) : 0,
    `미소 구간 ${pct(smileR)} · 표정 변화 ${Math.round(smileSd * 100)} · 긴장 지수 ${Math.round(ten)}`,
    smileR < .1 ? "발표 내내 표정 변화가 거의 없음" : ten > 40 ? "미간 찌푸림·입술 다물기 같은 긴장 신호가 잦음" : "내용에 따라 표정이 자연스럽게 바뀜",
    "인사·문제 제기·마무리에서 표정을 의식적으로 풀고, 문제를 말할 때는 진지한 표정으로 구분하기");
  const rG = PF.length > n * .2 && handR >= .15 ? band(actR * 100, 20, 70, 25) : null, rPost = PF.length > n * .2 ? .5 * lin(tiltM, 10, 3) + .5 * lin(sway, .25, .08) : null;
  add("태도·비언어", "제스처·자세", "NCA 8 신체 표현(제스처·자세)", 5, comb([rG, .6], [rPost, .4]),
    `손 보임 ${pct(handR)} · 손동작 ${pct(actR)} · 어깨 기울기 ${tiltM.toFixed(1)}° · 몸 흔들림 ${Math.round(sway * 100)}`,
    rPost == null ? "상반신이 화면에 잘 보이지 않아 측정하지 못함" : rG == null ? "손이 화면에 거의 보이지 않아 자세만 반영함" : actR < .2 ? "손동작이 거의 없음" : actR > .7 ? "손이 쉬지 않고 움직여 산만해 보일 수 있음" : rPost < .6 ? "몸이 기울거나 흔들림" : "안정된 자세에서 손동작을 씀",
    "숫자·단계를 말할 때 손가락으로 세고, 강조가 끝나면 손을 배꼽 높이로 내려 멈추기");
  add("태도·비언어", "자신감 (추정)", "NCA 8 종합(추정)", 5, comb([lin(snr, 10, 25), 1], [lin(aud, .5, .85), 1], [F.length ? lin(ten, 60, 30) : null, 1], [rFill, 1]),
    "성량·청중 응시·긴장 지수·군더더기를 합쳐 추정", "측정값 4가지를 합친 추정치이며 평가자 판단을 대신하지 않음", "성량, 시선, 군더더기 항목을 먼저 보완하면 함께 올라감");
  const na = "음성 받아쓰기 결과가 없어 측정하지 못함";
  add("구성", "도입", "NCA 4 구성(도입)", 5, hasStt ? .5 * (/(까요|니까|나요|여러분|\d)/.test(open) ? 1 : 0) + .5 * (/(오늘|발표|소개|말씀드릴|저희는|저는)/.test(open) ? 1 : 0) : null,
    hasStt ? `첫 30초: 질문·수치 ${/(까요|니까|나요|여러분|\d)/.test(open) ? "있음" : "없음"} · 주제 제시 ${/(오늘|발표|소개|말씀드릴|저희는|저는)/.test(open) ? "있음" : "없음"}` : "–",
    hasStt ? "첫 30초 안에 청중을 끄는 질문·수치와 주제 제시가 있는지 확인" : na, "첫 문장을 고객 문제 수치나 질문으로 시작하고, 30초 안에 '오늘 말씀드릴 것'을 밝히기");
  add("구성", "논리 전개", "NCA 4 구성(연결)", 5, hasStt ? lin(conn.length, 0, 4) : null,
    hasStt ? `연결 표현 ${conn.length}종${conn.length ? " (" + conn.slice(0, 4).join(", ") + ")" : ""}` : "–",
    hasStt ? (conn.length < 3 ? "순서·이유를 잇는 연결 표현이 적어 흐름이 끊겨 들릴 수 있음" : "연결 표현으로 흐름이 이어짐") : na, "'먼저, 다음으로, 그래서, 마지막으로'로 문제→해결→성장→팀 순서를 소리로 알려주기");
  const recap = /(정리하면|요약하면|다시 말해|결론적으로|핵심은)/.test(close), bye = /(감사합니다|이상입니다|마지막으로)/.test(close);
  add("구성", "마무리", "NCA 4 구성(결론)", 5, hasStt ? .5 * recap + .5 * bye : null,
    hasStt ? `핵심 재정리 ${recap ? "있음" : "없음"} · 맺음말 ${bye ? "있음" : "없음"}` : "–",
    hasStt ? (recap ? "핵심을 다시 정리하고 끝냄" : "끝부분에 핵심 메시지 재정리가 없음") : na, "마지막 20초에 '정리하면 ~입니다'로 핵심 한 문장을 다시 말하고 맺기");
  const dev = Math.abs(D - S.target) / S.target;
  add("구성", "시간 배분", "NCA 4 구성", 5, lin(dev, .4, .1), `발표 ${fmt(D)} / 목표 ${fmt(S.target)} (${D >= S.target ? "+" : "-"}${Math.round(dev * 100)}%)`,
    dev <= .1 ? "목표 시간에 맞춤" : D > S.target ? "목표 시간을 넘김" : "목표 시간보다 일찍 끝남", "부분별 시간을 정해 두고(도입 10%, 본론 75%, 마무리 15%) 타이머로 연습하기");
  add("청중 교감", "청중 반응 유도", "NCA 5 청중에 맞는 언어", 5, hasStt ? lin(ques + you, 0, 3) : null,
    hasStt ? `청중 질문 ${ques}회 · '여러분' ${you}회` : "–", hasStt ? (ques + you < 2 ? "청중에게 묻거나 부르는 표현이 적음" : "질문·호칭으로 청중을 끌어들임") : na,
    "'혹시 이런 경험 있으신가요?'처럼 심사위원이 속으로 답하게 만드는 질문을 1~2개 넣기");
  for (const x of it) { x.score = x.r == null ? null : x.max * x.r; x.grade = x.r == null ? "측정 불가" : x.r >= .8 ? "우수" : x.r >= .5 ? "충족" : "미흡"; }
  const AREAS = ["음성 전달", "태도·비언어", "구성", "청중 교감"];
  const areas = AREAS.map(a => { const m = it.filter(x => x.area === a && x.r != null); return { name: a, score: m.reduce((s, x) => s + x.score, 0), max: m.reduce((s, x) => s + x.max, 0), full: it.filter(x => x.area === a).reduce((s, x) => s + x.max, 0) }; });
  const sMax = areas.reduce((s, a) => s + a.max, 0), sScore = areas.reduce((s, a) => s + a.score, 0);
  const total = sMax ? Math.round(sScore / sMax * 100) : 0, voice = areas[0], voice30 = voice.max ? voice.score / voice.max * 30 : 0;
  const secs = []; for (let s = 0; s < Math.ceil(D); s++) { const b = vf.filter(v => v.t >= s && v.t < s + 1), a = af.filter(v => v.t >= s && v.t < s + 1 && v.v); secs.push({ s, g: b.length ? mean(b.map(v => "LCR".includes(v.zone) ? 1 : 0)) * 100 : 0, v: a.length ? cl((mean(a.map(v => v.db)) - noise) / 40 * 100, 0, 100) : 0 }); }
  return { at: Date.now(), D, it, areas, total, voice30, pass: total >= 70 && voice30 >= 18, secs, offRuns, text, hasStt, target: S.target };
}

/* 리포트 */
function report(a) {
  S.lastText = a.text; S.hasRep = true;
  const prev = hist.length ? hist[hist.length - 1] : null;
  const d = new Date(a.at);
  hist.push({ total: a.total, voice30: Math.round(a.voice30), pass: a.pass, at: `${d.getMonth() + 1}월 ${d.getDate()}일 ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`, areas: a.areas.map(x => [x.name, Math.round(x.score), x.max]), top: null });
  const meas = a.it.filter(x => x.r != null), top = [...meas].sort((x, y) => (y.max - y.score) - (x.max - x.score)).slice(0, 3);
  hist[hist.length - 1].top = top[0] ? top[0].name : null;
  try { localStorage.setItem(HK, JSON.stringify(hist.slice(-20))); } catch (e) {}
  const s = q("prep"); s.hidden = false;
  const marked = esc(a.text).split(" ").map(w => FILL.test(w) ? `<mark>${w}</mark>` : w).join(" ");
  s.innerHTML = `<h1>${top[0] ? `${esc(top[0].name)} 보강이 가장 급함` : "측정 항목 모두 참고 기준을 충족함"}</h1>
  <p class="sub">${fmt(a.D)} 발표 · 자동 측정 ${meas.length}/${a.it.length}개 항목${a.hasStt ? "" : " · 음성 받아쓰기 결과 없음"} · 영상 원본은 저장하지 않고 수치만 남김</p>
  <div class="score"><div class="big">${a.total}<small>/100</small></div>
   <div><b class="${a.pass ? "okc" : "noc"}">${a.pass ? "수료 기준 충족 (참고)" : "보완 후 재발표 권장 (참고)"}</b><br>
   <span class="hint">평가표 수료 기준: 총점 70점 이상, 음성 전달 18/30점 이상 · 이번 음성 전달 ${a.voice30.toFixed(1)}/30점 환산</span><br>
   <span class="hint">${prev ? `지난 분석 ${prev.total}점 → 이번 ${a.total}점 (${a.total - prev.total >= 0 ? "+" : ""}${a.total - prev.total})` : "다시 발표하고 분석하면 점수 변화가 표시됨"}</span></div></div>
  <div class="rows">${a.areas.map(x => `<div class="r"><div><b>${x.name}</b><br><small class="hint">${x.max < x.full ? `측정 ${x.max}/${x.full}점 범위` : `${x.full}점 만점`}</small></div><div class="trk"><div class="fill" style="width:${x.max ? x.score / x.max * 100 : 0}%"></div></div><div class="v">${x.max ? `${Math.round(x.score)}/${x.max}` : "측정 불가"}</div></div>`).join("")}</div>
  <h2 class="pri">고칠 우선순위 3</h2>
  <ol class="pl">${top.map(x => `<li><span class="lost">−${(x.max - x.score).toFixed(1)}점</span><b>${esc(x.area)} · ${esc(x.name)}</b><span>${esc(x.why)}</span><span class="hint">측정값: ${esc(x.val)}</span><span class="hint">보강 방향: ${esc(x.hint)}</span></li>`).join("")}</ol>
  <h2 class="pri">시간대별 변화</h2>
  <div class="pfig"><svg id="ptl" role="img" aria-label="초 단위 청중 응시율과 목소리 크기"></svg></div>
  <div class="lg"><span><i style="background:color-mix(in srgb,var(--ink) 18%,transparent);border-top:2px solid var(--ink)"></i>청중 응시율</span><span><i style="background:var(--ok)"></i>목소리 크기</span><span><i style="background:color-mix(in srgb,var(--red) 22%,transparent)"></i>원고·화면을 2초 이상 본 구간</span></div>
  <h2 class="pri">평가 항목별 결과</h2>
  <div class="scroll"><table class="stack"><thead><tr><th>영역</th><th>평가 항목</th><th>NCA 대응</th><th>측정값</th><th>등급</th><th class="n">점수</th></tr></thead><tbody>
  ${a.it.map(x => `<tr><td>${esc(x.area)}</td><td><b>${esc(x.name)}</b><br><small class="hint">${esc(x.why)}</small></td><td>${esc(x.nca)}</td><td>${esc(x.val)}</td><td><span class="gr g-${x.grade === "우수" ? "a" : x.grade === "충족" ? "b" : x.grade === "미흡" ? "c" : "n"}">${x.grade}</span></td><td class="n">${x.r == null ? "–" : `${x.score.toFixed(1)}/${x.max}`}</td></tr>`).join("")}
  <tr><td>내용</td><td><b>주제 적합성·메시지·근거·독창성</b></td><td>NCA 1·2·3</td><td colspan="3">IR덱 진단(질문형 작성 → 진단 리포트)에서 평가</td></tr>
  <tr><td>청중 교감</td><td><b>공감·몰입</b></td><td>–</td><td colspan="3">현장 평가자가 판단하는 항목이라 자동 측정에서 제외</td></tr>
  </tbody></table></div>
  ${a.hasStt ? `<details class="trans"><summary>인식된 발표 내용 보기 (군더더기 표시)</summary><p>${marked}</p></details>` : ""}
  <p class="hint" style="margin-top:16px">평가 기준: 발표 스피치 평가표(음성 전달·태도·비언어·구성·청중 교감 배점)와 NCA Competent Speaker 평가표의 전달 역량을 함께 적용함. 등급은 NCA 3단계(미흡·충족·우수) 방식. 수치 기준과 점수는 넥스트덱 시연용 참고 기준이며 실제 심사 점수를 뜻하지 않음. 점수는 자동 측정한 항목만으로 100점 환산함.</p>
  <div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:14px"><button class="btn" type="button" id="p-again">다시 발표하기</button><a class="btn ghost" href="#report" style="text-decoration:none;display:inline-flex;align-items:center">진단 리포트에서 종합 보기</a></div>`;
  const svg = s.querySelector("#ptl");
  const dr = () => {
    const W = svg.clientWidth, H = svg.clientHeight; if (!W || !a.secs.length) return;
    const L = 34, R = 10, T = 10, B = 24, iw = W - L - R, ih = H - T - B, X = t => L + t / a.D * iw, Y = v => T + (1 - v / 100) * ih;
    const step = a.D > 300 ? 60 : a.D > 150 ? 30 : W < 520 ? 20 : 10; let ticks = "";
    for (let t = 0; t <= a.D; t += step) ticks += `<text x="${X(t)}" y="${H - 6}" text-anchor="middle">${fmt(t)}</text>`;
    const last = a.secs[a.secs.length - 1].s + .5;
    svg.innerHTML = `${a.offRuns.map(w => `<rect x="${X(w[0])}" y="${T}" width="${Math.max(X(w[1]) - X(w[0]), 2)}" height="${ih}" fill="color-mix(in srgb,var(--red) 22%,transparent)"/>`).join("")}
    ${[0, 50, 100].map(v => `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join("")}
    <path d="M${X(.5)} ${Y(0)}${a.secs.map(x => "L" + X(x.s + .5).toFixed(1) + " " + Y(x.g).toFixed(1)).join("")}L${X(last)} ${Y(0)}Z" fill="color-mix(in srgb,var(--ink) 14%,transparent)" stroke="var(--ink)" stroke-width="2"/>
    <path d="${a.secs.map((x, i) => (i ? "L" : "M") + X(x.s + .5).toFixed(1) + " " + Y(x.v).toFixed(1)).join("")}" fill="none" stroke="var(--ok)" stroke-width="2"/>${ticks}`;
  };
  if (S.ro) S.ro.disconnect(); S.ro = new ResizeObserver(dr); S.ro.observe(svg);
  s.scrollIntoView({ behavior: "smooth", block: "start" });
  stat("분석 완료. 아래 리포트를 확인하세요.");
}

/* A4 AI 모의 심사: 규칙 기반 예상 질문 → 음성 답변 → 답변 평가 */
const QK = "nextdeck-qna-v1";
let qhist = []; try { qhist = JSON.parse(localStorage.getItem(QK)) || []; } catch (e) {}
const QA = { qs: [], i: -1, phase: "", cur: null, ans: [], tm: 0 };
const wsum = p => { const a = p.filter(x => x[0] != null); return a.length ? a.reduce((s, x) => s + x[0] * x[1], 0) / a.reduce((s, x) => s + x[1], 0) : null; };
async function loading(steps) {
  const L = q("pload"), ol = q("psteps");
  ol.innerHTML = steps.map(s => `<li>${esc(s)}</li>`).join(""); L.hidden = false;
  const li = [...ol.children];
  for (const x of li) { x.className = "on"; await new Promise(r => setTimeout(r, 1000)); x.className = "ok"; }
  L.hidden = true;
}
function setMode(m) {
  S.mode = m; const isQ = m === "qna";
  q("ph1").textContent = isQ ? "AI 모의 질의응답" : "AI 발표 분석";
  q("psub").textContent = isQ ? "AI 심사위원이 작성한 IR덱과 발표 내용을 바탕으로 예상 질문을 던짐. 실제 심사장처럼 소리 내어 답하면 질문 의도 반영, 근거, 결론 제시, 시선을 평가함." : PSUB;
  q("ppanel").hidden = isQ; q("qpanel").hidden = !isQ; q("pjudge").hidden = !isQ; if (isQ) requestAnimationFrame(placeJudge); if (!isQ) q("pvmode").hidden = true;
  q("prep").hidden = isQ || !S.hasRep; q("qrep").hidden = !isQ || !S.hasQRep;
  if (isQ && S.rec) stopRec();
  if (!isQ && QA.phase) qAbort();
}
function makeQs(n) {
  const d = window.NDDeck ? window.NDDeck() : { sec: {} }, sec = d.sec || {};
  const all = Object.values(sec).join(" ") + " " + (S.lastText || "");
  const nm = all.match(/'([^']{2,12})'|"([^"]{2,12})"|‘([^’]{2,12})’|“([^”]{2,12})”/);
  const name = nm ? nm.slice(1).find(Boolean) : null, svc = name ? `'${name}'` : "이 서비스";
  const jong = w => { const c = (w || "").replace(/['"‘’“”]/g, "").slice(-1).charCodeAt(0) - 0xAC00; return c >= 0 && c <= 11171 ? c % 28 : 0; };
  const ro = jong(svc) && jong(svc) !== 8 ? "으로" : "로", eun = jong(svc) ? "은" : "는";
  const num = (sec.problem || all).match(/\d[\d,.]*\s*(%|만\s*명|명|만\s*가구|가구|억|원|배)/);
  const price = (sec.scaleup || all).match(/(월\s*)?\d[\d,]*\s*원/);
  const pool = [
    { s: sec.problem, g: "고객이 겪는 문제의 크기를 숫자로 말씀해 주시겠어요?", q: num ? `말씀하신 ${num[0].replace(/\s+/g, " ")}이라는 수치는 어디서, 어떻게 확인하셨나요?` : "고객이 겪는 문제의 크기를 숫자로 말씀해 주시겠어요?", kw: /(조사|통계|설문|인터뷰|자료|출처|보고서|\d)/, need: "수치의 출처나 확인 방법" },
    { s: sec.solution, q: /(기존|경쟁)/.test(sec.solution || "") ? `기존 대안이 있는데도 고객이 ${svc}${ro} 바꿔야 하는 결정적인 이유는 무엇인가요?` : "비슷한 서비스가 이미 있을 텐데, 경쟁 서비스와 무엇이 다른가요?", g: /(기존|경쟁)/.test(sec.solution || "") ? "기존 대안이 있는데도 고객이 이 서비스로 바꿔야 하는 결정적인 이유는 무엇인가요?" : "", kw: /(차별|다르|다릅|대비|반면|경쟁|기존|\d)/, need: "경쟁 대비 차이" },
    { s: sec.scaleup, q: price ? `${price[0].replace(/\s+/g, " ")}이라는 가격은 어떤 근거로 정하셨나요?` : `${svc}${eun} 어떤 구조로 돈을 버나요? 누가 얼마를 냅니까?`, g: "이 서비스는 어떤 구조로 돈을 버나요? 누가 얼마를 냅니까?", kw: /(\d+\s*원|구독|수수료|가격|원가|지불|비교)/, need: "가격과 그 근거" },
    { s: sec.solution, q: "실제 고객에게 검증해 본 결과가 있나요? 몇 명에게 어떤 반응을 확인했나요?", kw: /(\d+\s*명|인터뷰|설문|테스트|베타|파일럿|사전)/, need: "검증 인원과 결과" },
    { s: sec.problem, q: `${svc}에 가장 먼저 돈을 낼 고객은 정확히 누구입니까?`, g: "이 서비스에 가장 먼저 돈을 낼 고객은 정확히 누구입니까?", kw: /(\d+\s*대|세|직장인|학생|가구|고객은|소상공인|기업|자영업)/, need: "구체적인 첫 고객" },
    { s: sec.team, q: "지금 팀에 부족한 역량은 무엇이고, 어떻게 보완할 계획인가요?", kw: /(채용|영입|외부|자문|협력|보완|교육|파트너)/, need: "보완 방법과 시기" },
    { s: sec.scaleup, q: "사업 첫해 목표 고객 수와 매출은 얼마이고, 그 근거는 무엇인가요?", kw: /\d+\s*(명|원|억|만)/, need: "숫자 목표와 근거" },
    { s: "", q: "지원금을 받으면 가장 먼저 어디에 얼마를 쓰실 계획인가요?", kw: /(\d+\s*(원|만|%)|개발|마케팅|시제품|인건비|외주)/, need: "사용처와 금액" }
  ];
  /* 작성 내용에 근거가 약한 주제부터 묻기 */
  const weak = pool.filter(p => !p.kw.test(p.s || "")), strong = pool.filter(p => p.kw.test(p.s || ""));
  const has = t => !!(window.ND_CLIPS && window.ND_CLIPS[t]);
  return [...weak, ...strong].slice(0, n).map(p => (has(p.q) || !p.g || !window.ND_CLIPS) ? p : { ...p, q: p.g });
}
let AUD = null;
function say(text, cb, parts) {
  const J = q("pjudge"); q("jbub").textContent = text; J.classList.add("talk");
  let done = false;
  const fin = () => { if (done) return; done = true; clearTimeout(to); if (AUD) { AUD.onended = AUD.onerror = null; } J.classList.remove("talk"); cb && cb(); };
  const to = setTimeout(fin, Math.min(30000, 3000 + text.length * 220));
  const C = window.ND_CLIPS || {}, list = (parts || [text]).map(t => C[t]);
  if (list.every(Boolean)) {
    try { speechSynthesis.cancel(); } catch (e) {}
    let i = 0;
    const next = () => { if (done) return; if (i >= list.length) return fin(); AUD = new Audio(list[i++]); AUD.onended = next; AUD.onerror = fin; AUD.play().catch(fin); };
    next(); return;
  }
  try {
    if (window.speechSynthesis) {
      speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text); u.lang = "ko-KR"; u.rate = 1.02;
      const v = speechSynthesis.getVoices().find(x => /^ko/i.test(x.lang)); if (v) u.voice = v;
      u.onend = fin; u.onerror = fin; speechSynthesis.speak(u);
    }
  } catch (e) {}
}
function qLive() {
  const all = (QA.cur ? QA.cur.stt.map(x => x.text).join(" ") : "") + " " + S.interim;
  q("qtx").textContent = all.trim() ? "…" + all.trim().slice(-140) : "듣는 중…";
}
function qBtns(running) { q("q-start").disabled = running || !S.stream; q("q-end").disabled = !running; q("q-next").disabled = true; q("q-next").classList.remove("go"); }
/* AI 심사위원 창: 기본 위치는 '자세 대기' 오른쪽, 마우스·손가락으로 끌어 옮김 */
let JPOS = null;
function clampJ(x, y) {
  const st = q("pjudge").parentElement, J = q("pjudge");
  return [Math.max(4, Math.min(x, st.clientWidth - J.offsetWidth - 4)), Math.max(4, Math.min(y, st.clientHeight - J.offsetHeight - 4))];
}
function placeJudge() {
  const J = q("pjudge"); if (J.hidden) return;
  let x, y;
  if (JPOS) { const st = J.parentElement; x = JPOS[0] * st.clientWidth; y = JPOS[1] * st.clientHeight; }
  else { const h = q("h-hand"); x = h.offsetLeft + h.offsetWidth + 12 + 12; y = 12; }
  [x, y] = clampJ(x, y); J.style.left = x + "px"; J.style.top = y + "px";
}
(function () {
  const J = q("pjudge"); let d = null;
  J.addEventListener("pointerdown", e => { d = { dx: e.clientX - J.offsetLeft, dy: e.clientY - J.offsetTop }; J.setPointerCapture(e.pointerId); J.classList.add("drag"); e.preventDefault(); });
  J.addEventListener("pointermove", e => { if (!d) return; const [x, y] = clampJ(e.clientX - d.dx, e.clientY - d.dy); J.style.left = x + "px"; J.style.top = y + "px"; });
  const up = () => { if (!d) return; d = null; J.classList.remove("drag"); const st = J.parentElement; JPOS = [J.offsetLeft / st.clientWidth, J.offsetTop / st.clientHeight]; };
  J.addEventListener("pointerup", up); J.addEventListener("pointercancel", up);
  addEventListener("resize", placeJudge);
})();
function qStart() {
  if (!S.stream) { stat("먼저 카메라·마이크를 켜세요."); return; }
  QA.qs = makeQs(+q("qn").value); QA.i = -1; QA.ans = []; QA.phase = "cal";
  S.cal = { yaw: [], pitch: [], db: [] }; S.calDone = false; S.base = { yaw: 0, pitch: 0, noise: -55 };
  q("qrep").hidden = true; qBtns(true); q("pvmode").hidden = false;
  q("jbub").textContent = "곧 질문을 시작합니다"; cue("잠깐! 정면을 보고 2초간 조용히 기다리세요");
  stat("기준을 맞추는 중입니다.");
  setTimeout(() => {
    if (QA.phase !== "cal") return;
    finishCal(); cue(""); QA.phase = "intro";
    say(`안녕하세요. 발표 잘 들었습니다. 지금부터 질문 ${QA.qs.length}개를 드리겠습니다.`, nextQ);
  }, 2000);
}
function nextQ() {
  if (!QA.phase) return;
  QA.i++;
  if (QA.i >= QA.qs.length) { qFinish(); return; }
  QA.phase = "ask"; const Q = QA.qs[QA.i];
  q("q-prog").textContent = `질문 ${QA.i + 1}/${QA.qs.length}`; q("q-next").disabled = true; q("q-next").classList.remove("go");
  stat("AI 심사위원이 질문하는 중…");
  say(`질문 ${QA.i + 1}. ${Q.q}`, beginAns, [`질문 ${QA.i + 1}.`, Q.q]);
}
function beginAns() {
  if (QA.phase !== "ask") return;
  const Q = QA.qs[QA.i];
  QA.phase = "ans"; QA.cur = { q: Q, vf: [], af: [], stt: [], t0: performance.now() };
  S.sink = QA.cur.stt; S.sinkT0 = QA.cur.t0; S.onStt = qLive; S.interim = ""; sttStart();
  q("jbub").textContent = Q.q; q("qtx").textContent = "듣는 중…";
  q("q-next").disabled = false; q("q-next").classList.add("go");
  stat("답변하세요. 다 말했으면 답변 완료를 누르세요 (최대 1분 30초).");
  QA.tm = setInterval(() => {
    const t = (performance.now() - QA.cur.t0) / 1000;
    q("q-prog").textContent = `질문 ${QA.i + 1}/${QA.qs.length} · 답변 ${fmt(t)}`;
    if (t >= 90) endAns();
  }, 500);
}
function endAns() {
  if (QA.phase !== "ans") return;
  clearInterval(QA.tm); sttStop(); QA.phase = "wait"; QA.ans.push(QA.cur);
  q("q-next").disabled = true; q("q-next").classList.remove("go");
  q("jbub").textContent = "네, 알겠습니다.";
  setTimeout(() => { if (QA.phase === "wait") { QA.phase = "next"; nextQ(); } }, 1200);
}
function qAbort() {
  clearInterval(QA.tm); sttStop(); try { speechSynthesis.cancel(); } catch (e) {} if (AUD) { AUD.onended = AUD.onerror = null; AUD.pause(); }
  QA.phase = ""; cue(""); q("pjudge").classList.remove("talk"); qBtns(false); q("pvmode").hidden = true;
}
async function qFinish() {
  if (!QA.phase) return;
  if (QA.phase === "ans") { clearInterval(QA.tm); sttStop(); if (QA.cur.af.length > 60) QA.ans.push(QA.cur); }
  qAbort();
  if (!QA.ans.length) { stat("답변한 질문이 없어 리포트를 만들지 않음."); q("jbub").textContent = "다시 하려면 모의 질의응답 시작을 누르세요."; return; }
  say("수고하셨습니다. 답변 분석 결과를 보여 드리겠습니다.");
  q("q-start").disabled = true;
  await loading(["답변 받아쓰기 정리", "질문 의도 반영 여부 확인", "답변 평가 채점"]);
  q("q-start").disabled = !S.stream;
  qReport(QA.ans.map(qEval));
}
function qEval(a) {
  const af = a.af, D = af.length ? af[af.length - 1].t : 0;
  const text = a.stt.map(x => x.text).join(" ").trim(), has = (text.match(/[가-힣]/g) || []).length >= 8;
  const first = a.stt.length ? a.stt[0].text.trim() : "";
  const words = text.split(/\s+/).filter(Boolean), fills = words.filter(w => FILL.test(w)).length, fpm = D > 5 ? fills / (D / 60) : fills;
  const fv = af.find(x => x.v), delay = fv ? fv.t : D;
  const vf = a.vf, aud = vf.length ? vf.filter(v => "LCR".includes(v.zone)).length / vf.length : 0;
  const fit = has ? (a.q.kw.test(text) ? 1 : 0) : null, ev = has ? (/\d|조사|인터뷰|설문|데이터|사례|출처|실제로|결과/.test(text) ? 1 : 0) : null;
  const con = has ? (/^(네|예|아니요|아닙니다|결론|핵심|정확히|말씀드리면|저희는|\d)/.test(first) || /\d/.test(first.slice(0, 20)) ? 1 : .3) : null;
  const parts = [
    ["질문 의도 반영", .25, fit, has ? (fit ? `'${a.q.need}'이 들어감` : `'${a.q.need}'이 없음`) : "받아쓰기 결과 없음", `질문이 묻는 '${a.q.need}'부터 바로 답하기`],
    ["근거·수치", .2, ev, has ? (ev ? "숫자·조사·사례 있음" : "근거 없음") : "–", "숫자, 조사 결과, 실제 사례 중 하나로 주장 뒷받침하기"],
    ["결론 먼저", .15, con, has ? (con === 1 ? "첫 문장에 결론" : "결론이 늦게 나옴") : "–", "첫 문장에 '네, ~입니다'처럼 결론을 말하고 이유를 붙이기"],
    ["답변 길이", .1, band(D, 20, 90, 20), fmt(D), D < 20 ? "결론·근거·계획 세 문장으로 답을 채우기" : "1분 안에 핵심만 말하기"],
    ["군더더기", .1, has ? lin(fpm, 10, 2) : null, `${fills}회`, "생각할 때 '어, 음' 대신 1초 멈추기"],
    ["답변 시작", .1, lin(delay, 6, 2), `질문 후 ${delay.toFixed(1)}초`, "질문을 받으면 3초 안에 결론부터 말하기 시작하기"],
    ["시선", .1, vf.length ? lin(aud, .5, .85) : null, `청중 응시 ${pct(aud)}`, "질문한 심사위원을 보며 시작하고 다른 심사위원에게도 시선 나누기"]
  ];
  const sc = wsum(parts.map(p => [p[2], p[1]]));
  return { q: a.q.q, text, D, parts, score: Math.round((sc || 0) * 100) };
}
function qReport(res) {
  S.hasQRep = true;
  const total = Math.round(mean(res.map(r => r.score)));
  const labs = res[0].parts.map(p => p[0]);
  const avg = labs.map((l, i) => [l, mean(res.map(r => r.parts[i][2]).filter(x => x != null))]).filter(x => !isNaN(x[1])).sort((a, b) => a[1] - b[1]);
  const weakest = avg.length && avg[0][1] < .6 ? avg[0][0] : null;
  const d = new Date();
  qhist.push({ total, n: res.length, top: weakest, at: `${d.getMonth() + 1}월 ${d.getDate()}일 ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}` });
  try { localStorage.setItem(QK, JSON.stringify(qhist.slice(-20))); } catch (e) {}
  const prev = qhist.length > 1 ? qhist[qhist.length - 2] : null;
  const g = r => r == null ? ["n", "측정 불가"] : r >= .8 ? ["a", "우수"] : r >= .5 ? ["b", "충족"] : ["c", "미흡"];
  const s = q("qrep"); s.hidden = false;
  s.innerHTML = `<h1>${weakest ? `질의응답에서 '${esc(weakest)}' 보강이 가장 급함` : "질의응답 대응이 참고 기준을 충족함"}</h1>
  <p class="sub">질문 ${res.length}개 · 답변 영상은 저장하지 않고 받아쓰기·측정값만 남김</p>
  <div class="score"><div class="big">${total}<small>/100</small></div><div><b>모의 질의응답 점수 (참고)</b><br><span class="hint">${prev ? `지난 모의 질의응답 ${prev.total}점 → 이번 ${total}점 (${total - prev.total >= 0 ? "+" : ""}${total - prev.total})` : "다시 모의 질의응답를 하면 점수 변화가 표시됨"}</span></div></div>
  <div class="qa">${res.map((r, i) => `<article class="qc"><div class="qh"><b>질문 ${i + 1}</b><span class="qs">${r.score}점</span></div><p class="qq">${esc(r.q)}</p>
   <p class="qa-a"><span class="hint">내 답변 (인식된 말)</span><br>${r.text ? esc(r.text).split(" ").map(w => FILL.test(w) ? `<mark>${w}</mark>` : w).join(" ") : "인식된 말이 없음"}</p>
   <div class="chips">${r.parts.map(p => `<span class="gr g-${g(p[2])[0]}">${esc(p[0])}: ${esc(p[3])}</span>`).join("")}</div>
   ${r.parts.filter(p => p[2] != null && p[2] < .6).length ? `<ul class="hint">${r.parts.filter(p => p[2] != null && p[2] < .6).map(p => `<li>${esc(p[4])}</li>`).join("")}</ul>` : `<p class="hint">이 답변은 측정 항목이 모두 참고 기준을 충족함.</p>`}</article>`).join("")}</div>
  <p class="hint" style="margin-top:16px">질문은 작성한 IR덱·발표 내용과 지원사업 심사에서 자주 나오는 질문 유형을 바탕으로, 근거가 약한 주제부터 규칙에 따라 고름. 답변 점수는 받아쓰기·음성·시선 측정값으로 계산한 참고 점수이며 실제 심사 결과를 뜻하지 않음.</p>
  <div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:14px"><button class="btn" type="button" id="q-again">다시 모의 질의응답</button><a class="btn ghost" href="#report" style="text-decoration:none;display:inline-flex;align-items:center">최종 진단 리포트로</a></div>`;
  s.scrollIntoView({ behavior: "smooth", block: "start" });
  stat("모의 질의응답 리포트 완료. 아래에서 확인하세요.");
}

root.addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b) return;
  if (b.id === "p-cam") S.stream ? stopCam() : cam();
  if (b.id === "p-rec") S.rec ? stopRec() : startRec();
  if (b.id === "p-ana") runAnalysis();
  if (b.id === "q-cam") S.stream ? stopCam() : cam();
  if (b.id === "q-start") qStart();
  if (b.id === "q-next") endAns();
  if (b.id === "q-end") qFinish();
  if (b.id === "q-again") { window.scrollTo({ top: 0, behavior: "smooth" }); q("qrep").hidden = true; }
  if (b.id === "p-again") { window.scrollTo({ top: 0, behavior: "smooth" }); stat(S.stream ? "발표 시작을 누르세요." : "카메라·마이크를 켜세요."); }
});
if (location.search.includes("debug")) window.NDPitchDebug = { S, analyze, report, QA, qStart, endAns, qFinish, makeQs };
window.NDPitch = {
  view(app, mode) { if (!app.contains(root)) app.replaceChildren(root); setMode(mode || "pitch"); },
  leave() { if (S.stream) stopCam(); },
  last() { return hist.length ? hist[hist.length - 1] : null; },
  lastQna() { return qhist.length ? qhist[qhist.length - 1] : null; }
};
})();
