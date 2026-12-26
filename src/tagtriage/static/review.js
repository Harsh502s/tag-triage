// User text only ever reaches the page through textContent, never as HTML.
const $ = (id) => document.getElementById(id);

function el(tag, text, attrs = {}) {
  const node = Object.assign(document.createElement(tag), attrs);
  if (text !== undefined) node.textContent = text;
  return node;
}

async function call(url, body, headers = {}) {
  const options = body && {
    method: "POST",
    headers: { "Content-Type": "application/json", ...headers },
    body: JSON.stringify(body),
  };
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    const detail = data.detail;
    throw new Error(typeof detail === "string" ? detail : detail.map((e) => e.msg).join("; "));
  }
  return data;
}

function card(item) {
  const box = el("article");
  box.append(el("h3", item.title), el("p", item.body, { className: "body" }));
  for (const s of item.suggestions) {
    const label = el("label", undefined, { className: "choice" });
    label.append(el("input", undefined, { type: "checkbox", value: s.tag }),
      ` ${s.tag} (${Math.round(s.p * 100)}%)`);
    box.append(label);
  }
  const other = el("input", undefined, { placeholder: "another tag" });
  other.setAttribute("list", "vocab");
  other.setAttribute("aria-label", "Another tag");
  const save = el("button", "Save tags", { type: "button" });
  save.onclick = async () => {
    const tags = [...box.querySelectorAll("input:checked")].map((i) => i.value);
    if (other.value.trim()) tags.push(other.value.trim());
    try {
      await call(`/review/${item.id}`, { tags }, { "X-Review-Token": $("token").value });
      box.remove();
      $("status").textContent = "Saved.";
    } catch (error) {
      $("status").textContent = error.message;
    }
  };
  box.append(other, save);
  return box;
}

async function load() {
  const data = await call("/review/items");
  $("token-row").hidden = !data.token_required;
  $("vocab").replaceChildren(...data.tags.map((t) => el("option", undefined, { value: t })));
  $("items").replaceChildren(...data.items.map(card));
  if (!data.items.length) $("items").append(el("p", "Nothing to review."));
}

$("ask").onsubmit = async (event) => {
  event.preventDefault();
  const form = new FormData(event.target);
  try {
    const r = await call("/tag", Object.fromEntries(form));
    $("result").textContent = r.decision === "auto"
      ? `Tagged automatically: ${r.tags.join(", ")}`
      : "Not sure enough: added to the review queue.";
    if (r.decision === "review") await load();
  } catch (error) {
    $("result").textContent = error.message;
  }
};

load().catch((error) => { $("status").textContent = error.message; });
