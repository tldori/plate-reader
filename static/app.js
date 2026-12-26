const $ = id => document.getElementById(id);
const drop = $("drop"), input = $("files");
let selected = [];
let plateInputs = [];

function addFiles(list) {
  const images = [...list].filter(f => f.type.startsWith("image/"));
  selected = selected.concat(images).slice(0, 10);
  renderPreviews();
}

function renderPreviews() {
  $("previews").replaceChildren(...selected.map((file, i) => {
    const item = element("li");
    const img = element("img");
    img.src = URL.createObjectURL(file);
    img.alt = file.name;
    const remove = element("button", "\u00d7", "remove");
    remove.setAttribute("aria-label", `Remove ${file.name}`);
    remove.onclick = () => { selected.splice(i, 1); renderPreviews(); };
    item.append(img, remove);
    return item;
  }));
  $("run").disabled = $("clear").disabled = selected.length === 0;
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;  // never inject HTML
  if (className) node.className = className;
  return node;
}

input.onchange = () => { addFiles(input.files); input.value = ""; };
["dragenter", "dragover"].forEach(e => drop.addEventListener(e, ev => {
  ev.preventDefault(); drop.classList.add("over");
}));
["dragleave", "drop"].forEach(e => drop.addEventListener(e, ev => {
  ev.preventDefault(); drop.classList.remove("over");
}));
drop.addEventListener("drop", ev => addFiles(ev.dataTransfer.files));
document.addEventListener("paste", ev => addFiles(ev.clipboardData.files));

$("clear").onclick = () => {
  selected = []; plateInputs = [];
  renderPreviews();
  $("results").replaceChildren();
  $("results-section").hidden = true;
  $("status").textContent = "";
};

$("run").onclick = async () => {
  const form = new FormData();
  selected.forEach(file => form.append("images", file));
  $("run").disabled = true;
  $("status").textContent = "Recognizing\u2026";
  try {
    const response = await fetch("/api/recognize", {method: "POST", body: form});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    showResults(data.results);
    $("status").textContent = "Done. Results were saved to the database.";
  } catch (error) {
    $("status").textContent = `Error: ${error.message || "the server could not be reached"}`;
  }
  $("run").disabled = selected.length === 0;
};

function showResults(results) {
  plateInputs = [];
  $("results").replaceChildren(...results.map(result => {
    const card = element("article", undefined, "result");
    card.append(element("h3", result.filename));
    if (result.error) { card.append(element("p", result.error, "error")); return card; }

    const image = element("img", undefined, "annotated");
    image.src = `/files/${result.result_file}`;
    image.alt = "Detected plates";
    const list = element("div", undefined, "plate-list");
    if (!result.plates.length) list.append(element("p", "No license plate found.", "muted"));
    result.plates.forEach(plate => list.append(plateRow(plate)));
    list.append(element("p", `Processed in ${result.processing_ms} ms`, "muted"));
    card.append(image, list);
    return card;
  }));
  $("count").textContent = plateInputs.length;
  $("results-section").hidden = false;
  $("results-section").scrollIntoView({behavior: "smooth"});
}

function plateRow(plate) {
  const row = element("div", undefined, "plate");
  const text = element("input", undefined, "mono");
  text.value = plate.text;
  text.setAttribute("aria-label", "Plate number");
  plateInputs.push(text);

  const save = element("button", "Save", "button secondary");
  save.onclick = async () => {
    const response = await fetch(`/api/plates/${plate.id}`, {
      method: "PATCH",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: text.value}),
    });
    const data = await response.json();
    if (response.ok) text.value = data.text;
    save.textContent = response.ok ? "Saved" : "Invalid";
    setTimeout(() => save.textContent = "Save", 1500);
  };

  const percent = value => `${Math.round(value * 100)}%`;
  const meta = element("span",
    `${plate.type} \u00b7 detection ${percent(plate.det_conf)} \u00b7 reading ${percent(plate.ocr_conf)}`, "muted");
  row.append(text, save, meta);
  return row;
}

const allText = () => plateInputs.map(i => i.value).join("\n");
$("copy-all").onclick = async () => {
  await navigator.clipboard.writeText(allText());
  $("status").textContent = "Copied to clipboard.";
};
$("download").onclick = () => {
  const link = element("a");
  link.href = URL.createObjectURL(new Blob([allText()], {type: "text/plain"}));
  link.download = "plates.txt";
  link.click();
};
