const $ = id => document.getElementById(id);
const datasets = {india:"India + EV", stanford:"Stanford Cars", both:"Both datasets"};
const sources = key => key === "both" ? ["india", "stanford"] : [key];
const percent = value => (100 * value).toFixed(1) + "%";
const tabs = document.querySelectorAll("nav button");
let models, result, upload, selected = 0, page = "recognition", pending;

function element(tag, text, style) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (style) node.className = style;
  return node;
}

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw Error(error.detail || "Analysis failed. Check the local server.");
  }
  return response;
}

function status(message, ready = false) {
  $("online").textContent = message;
  $("online").classList.toggle("ready", ready);
}

function showPage(next) {
  page = next;
  tabs.forEach(tab => {
    const active = tab.dataset.tab === page;
    tab.classList.toggle("active", active);
    $(tab.dataset.tab).hidden = !active;
    if (active) document.querySelector("h1").textContent =
      page === "recognition" ? "Vehicle recognition" : tab.textContent;
  });
  const comparing = page === "comparison";
  document.querySelectorAll(".toolbar label").forEach((label, i) => label.hidden = comparing && i > 0);
  $("upload").hidden = comparing;
  if (comparing) renderReport();
  else if (!result && !pending) analyze();
  else render();
}

function updateDataset() {
  $("method").replaceChildren(...models[$("dataset").value].map(name => new Option(name, name)));
  result = null;
  pending?.abort();
  pending = null;
  if (page === "comparison") renderReport();
  else analyze();
}

async function analyze() {
  pending?.abort();
  const controller = new AbortController();
  pending = controller;
  const signal = controller.signal;
  const key = $("dataset").value;
  selected = 0;
  result = null;
  render();
  status("Analyzing…");
  $("notice").textContent = "";
  $("filename").textContent = upload?.name || datasets[key] + " sample";
  $("info").textContent = "Detecting vehicles…";
  $("matches").textContent = "Analyzing image…";
  $("photo").removeAttribute("src");
  try {
    const keys = sources(key);
    const file = upload || await (await request("/api/sample/" + keys[0], {signal})).blob();
    const runs = await Promise.all(keys.map(async source => {
      const response = await request("/api/analyze/" + source, {method:"POST", body:file, signal});
      return response.json();
    }));
    if (signal.aborted) return;
    result = combineResults(keys, runs);
    $("photo").src = result.image;
    status("System online", true);
    render();
  } catch (error) {
    if (signal.aborted) return;
    $("notice").textContent = error.message;
    $("matches").textContent = "Upload another photo to continue.";
    $("info").textContent = "";
    status("Analysis interrupted");
  } finally {
    if (controller === pending) pending = null;
  }
}

function combineResults(keys, runs) {
  const first = runs[0];
  if (runs.length === 1) return first;
  // Both requests use the same image and detector. Match identical crops even if order differs.
  const second = new Map(runs[1].cars.map(car => [car.box.join(), car.matches]));
  if (first.cars.length !== second.size || first.cars.some(car => !second.has(car.box.join()))) {
    throw Error("Vehicle detections differed between runs. Try the image again.");
  }
  first.seconds += runs[1].seconds;
  for (const car of first.cars) {
    car.byDataset = {[keys[0]]:car.matches, [keys[1]]:second.get(car.box.join())};
  }
  return first;
}

function chooseFile(file) {
  if (!file) return;
  if (file.size > 20 * 1024 * 1024) {
    $("notice").textContent = "Choose a photo up to 20 MB.";
    return;
  }
  upload = file;
  analyze();
}

function drawBox(car, index) {
  const [x,y,w,h] = car.box;
  const button = element("button", undefined, "box");
  const active = selected === index;
  button.classList.toggle("selected", active);
  button.classList.toggle("low", y < .13);
  button.setAttribute("aria-label", "Select vehicle " + (index+1));
  Object.assign(button.style, {left:x*100+"%", top:y*100+"%", width:w*100+"%", height:h*100+"%"});
  const title = active ? "Vehicle " + (index+1) + " · " + percent(car.score) : String(index+1);
  const badge = element("span", title);
  if (x > .6) Object.assign(badge.style,{left:"auto",right:"-2px"});
  button.append(badge);
  button.onclick = () => { selected = index; render(); };
  $("boxes").append(button);
}

function ranked(car, method) {
  const entries = Object.entries(car.byDataset || {[$("dataset").value]:car.matches});
  return entries.flatMap(([source, predictions]) =>
    predictions[method].map(([label, score]) => [label, score, source])
  ).sort((a,b) => b[1]-a[1]);
}

function renderMatches(car) {
  const method = $("method").value;
  const matches = ranked(car, method).slice(0,5);
  const [name, score] = matches[0];
  const uncertain = score * 100 < Number($("confidence").value);
  const identity = element("div", undefined, "identity");
  const title = element("div");
  title.append(element("h3", uncertain ? "Low confidence" : name),
    element("small", $("method").value + " classification confidence"));
  const ring = element("div", undefined, "ring");
  ring.style.setProperty("--score", score*100+"%");
  ring.append(element("b", percent(score)));
  identity.append(title,ring);
  $("matches").append(identity);
  if (car.byDataset) {
    const comparison = element("div",undefined,"pair");
    for (const [source, predictions] of Object.entries(car.byDataset)) {
      const [label, probability] = predictions[method][0];
      const card = element("div");
      card.append(element("small",datasets[source]),element("strong",label),
        element("b",percent(probability)));
      comparison.append(card);
    }
    $("matches").append(comparison, element("small","Scores come from separate models. The stronger score is a suggested match."));
  }
  $("matches").append(element("h4","Top 5 matches"));
  matches.forEach(([label, probability, source], index) => {
    const row = element("div",undefined,"candidate" + (index ? "" : " best"));
    const name = element("span",label);
    if (car.byDataset) name.append(element("small",datasets[source]));
    row.append(name,element("b",percent(probability)));
    const track = element("div",undefined,"track");
    const bar = element("div",undefined,index ? "" : "best");
    bar.style.width = probability*100+"%";
    track.append(bar);
    $("matches").append(row,track);
  });
  for (const method of Object.keys(car.matches)) {
    const block = element("div");
    const [label, probability, source] = ranked(car,method)[0];
    block.append(element("small", car.byDataset ? method + " · " + datasets[source] : method),
      element("strong",label + " · " + percent(probability)));
    $("methods").append(block);
  }
}

function preview(node) {
  $("preview").replaceChildren(node);
  document.querySelector("dialog").showModal();
}

function render() {
  for (const id of ["boxes","vehicle","methods","matches","featureCount"]) $(id).replaceChildren();
  const grids = document.querySelectorAll(".tiles");
  grids.forEach(grid => grid.replaceChildren());
  $("expand").disabled = !result;
  if (!result) return;
  const cars = result.cars.filter(car => car.score*100 >= Number($("detection").value));
  $("info").textContent = cars.length + (cars.length === 1 ? " vehicle" : " vehicles") +
    " · " + result.seconds.toFixed(2) + " s";
  $("vehicle").disabled = !cars.length;
  if (!cars.length) {
    const message = "No vehicle found. Lower the detection threshold or choose a closer photo.";
    $("matches").textContent = message;
    $("featureCount").textContent = message;
    return;
  }
  if (selected >= cars.length) selected = 0;
  cars.forEach((car,i) => {
    $("vehicle").add(new Option("Vehicle " + (i+1), i));
    drawBox(car,i);
  });
  $("vehicle").value = selected;
  const car = cars[selected];
  renderMatches(car);
  $("featureCount").textContent = "Vehicle " + (selected+1) + " · " + car.features + " features";
  const crop = document.createElement("canvas");
  const photo = $("photo");
  if (photo.naturalWidth && photo.complete) {
    const [x,y,w,h] = car.box;
    crop.width = Math.round(w*photo.naturalWidth);
    crop.height = Math.round(h*photo.naturalHeight);
    crop.getContext("2d").drawImage(photo,-Math.round(x*photo.naturalWidth),-Math.round(y*photo.naturalHeight));
  }
  grids.forEach(grid => {
    const views = grid.closest("#processing") && crop.width && photo.complete ?
      {"Vehicle crop":crop.toDataURL(), ...car.views} : car.views;
    for (const [name, src] of Object.entries(views)) {
      const tile = element("button",undefined,"tile");
      const img = new Image();
      img.src = src;
      img.alt = name;
      tile.append(img,element("span",name));
      tile.onclick = () => preview(img.cloneNode());
      grid.append(tile);
    }
  });
}

async function renderReport() {
  const key = $("dataset").value;
  const section = $("comparison");
  section.textContent = "Loading results…";
  try {
    const reports = await Promise.all(sources(key).map(async source =>
      [source, await (await request("/api/report/" + source)).json()]));
    if (key !== $("dataset").value) return;
    section.replaceChildren();
    for (const [source, data] of reports) appendReport(section, source, data);
    status("System online", true);
  } catch (error) { section.textContent = error.message; }
}

function appendReport(section, key, data) {
    const panel = element("article",undefined,"panel");
    panel.append(element("h2",datasets[key] + " · Held-out classification"));
    const table = element("table");
    const header = table.createTHead().insertRow();
    const keys = Object.keys(data.models[0]);
    keys.forEach(key => header.append(element("th",key)));
    for (const row of data.models) {
      const tr = table.insertRow();
      keys.forEach(key => tr.insertCell().textContent = row[key] ?? "—");
    }
    panel.append(table);
    section.append(panel);
    function group(name, values) {
      const card = element("article",undefined,"panel");
      card.append(element("h2",name));
      section.append(card);
      for (const [title, value] of Object.entries(values)) {
        if (Array.isArray(value)) card.append(element("p",title + " · " + (value.join(", ") || "None")));
        else if (typeof value === "object") group(title,value);
        else card.append(element("p",title + " · " + Number(value.toFixed(4))));
      }
    }
    if (data.coverage) {
      panel.append(element("p","EV additions are a subset of the test crops. Similar gallery photos may inflate accuracy."));
      group("Dataset coverage",data.coverage);
    } else {
      group("Localization and efficiency",data.pipeline);
      section.append(element("h2","Failure review"));
      data.failures.forEach(text => section.append(element("p",text)));
    }
}

$("photo").onload = () => {
  const ratio = $("photo").naturalWidth / $("photo").naturalHeight;
  $("frame").style.setProperty("--max",ratio*530+"px");
  $("frame").style.setProperty("--zoom",ratio*78+"vh");
  render();
};
$("dataset").onchange = updateDataset;
$("method").onchange = render;
$("vehicle").onchange = () => { selected = Number($("vehicle").value); render(); };
$("sample").onclick = () => { upload = null; analyze(); };
$("upload").onclick = () => $("file").click();
$("file").onchange = event => { chooseFile(event.target.files[0]); event.target.value = ""; };
$("expand").onclick = () => {
  const frame = $("frame").cloneNode(true);
  frame.inert = true;
  preview(frame);
};
$("close").onclick = () => document.querySelector("dialog").close();
$("showAll").onclick = () => showPage("processing");
$("back").onclick = () => showPage("recognition");
tabs.forEach(tab => tab.onclick = () => showPage(tab.dataset.tab));
for (const id of ["confidence","detection"]) {
  const control = $(id);
  control.oninput = () => {
    $(id[0]+"val").textContent = control.value+"%";
    control.style.setProperty("--fill",100*(control.value-control.min)/(control.max-control.min)+"%");
    render();
  };
  control.oninput();
}
document.ondragover = event => { event.preventDefault(); document.body.classList.add("drag"); };
document.ondragleave = () => document.body.classList.remove("drag");
document.ondrop = event => {
  event.preventDefault();
  document.body.classList.remove("drag");
  if (page !== "comparison") chooseFile(event.dataTransfer.files[0]);
};

async function start() {
  try {
    models = await (await request("/api/models")).json();
    const shared = models.india?.filter(name => models.stanford?.includes(name));
    if (shared?.length) models.both = shared;
    Object.keys(models).forEach(key => $("dataset").add(new Option(datasets[key],key)));
    updateDataset();
  } catch (error) { status("Offline"); $("notice").textContent = error.message; }
}
start();
