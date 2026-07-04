document.addEventListener("DOMContentLoaded", () => {
  const API_URL = "http://127.0.0.1:8000/predict";

  // ── DOM Elements ──────────────────────────────────────────────────────
  const imageInput = document.getElementById("imageInput");
  const uploadBox = document.getElementById("uploadBox");
  const previewImage = document.getElementById("previewImage");
  const previewPlaceholder = document.getElementById("previewPlaceholder");
  const previewBox = document.querySelector(".preview-box");
  const predictBtn = document.getElementById("predictBtn");
  const loadingEl = document.getElementById("loading");
  const resultCard = document.getElementById("result");
  const diseaseName = document.getElementById("diseaseName");
  const confidenceEl = document.getElementById("confidence");
  const confidenceFill = document.getElementById("confidenceFill");
  const descriptionEl = document.getElementById("description");
  const adviceList = document.getElementById("adviceList");
  const medicineList = document.getElementById("medicineList");
  const medicineSection = document.querySelector(".medicine-section");

  // ── Helpers ───────────────────────────────────────────────────────────
  function setLoading(msg) {
    loadingEl.innerHTML = `<div class="spinner"></div><p>${msg}</p>`;
    loadingEl.classList.remove("hidden");
  }
  function hideLoading() {
    loadingEl.classList.add("hidden");
  }

  // ── Validate ảnh phía client (kích thước + tỷ lệ cơ bản) ─────────────
  function clientValidate(file) {
    return new Promise((resolve) => {
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        URL.revokeObjectURL(url);
        const w = img.width;
        const h = img.height;
        const ratio = w / h;
        if (w < 100 || h < 100)
          return resolve({
            ok: false,
            msg: "Ảnh quá nhỏ (tối thiểu 100×100px).",
          });
        if (ratio < 0.2 || ratio > 5)
          return resolve({ ok: false, msg: "Tỷ lệ khung hình không phù hợp." });
        resolve({ ok: true });
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        resolve({ ok: false, msg: "Không đọc được file ảnh." });
      };
      img.src = url;
    });
  }

  // ── Drag & Drop ───────────────────────────────────────────────────────
  uploadBox.addEventListener("click", () => imageInput.click());
  uploadBox.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadBox.style.borderColor = "#ff7a00";
    uploadBox.style.background = "#fff5eb";
  });
  uploadBox.addEventListener("dragleave", () => {
    uploadBox.style.borderColor = "#e0e0e0";
    uploadBox.style.background = "#f8f9fa";
  });
  uploadBox.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadBox.style.borderColor = "#e0e0e0";
    uploadBox.style.background = "#f8f9fa";
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) {
      imageInput.files = e.dataTransfer.files;
      showPreviewFromFile(file);
    } else {
      alert("Vui lòng chọn file ảnh (JPG, PNG, JPEG).");
    }
  });

  // ── Preview ───────────────────────────────────────────────────────────
  function showPreviewFromFile(file) {
    const reader = new FileReader();
    reader.onload = (ev) => {
      previewImage.src = ev.target.result;
      previewImage.style.display = "block";
      previewPlaceholder.style.display = "none";
      previewBox.classList.add("has-image");
      predictBtn.disabled = false;
      resultCard.classList.add("hidden");
      medicineSection.style.display = "none";
    };
    reader.readAsDataURL(file);
  }

  imageInput.addEventListener("change", (e) => {
    if (e.target.files[0]) showPreviewFromFile(e.target.files[0]);
  });

  // ── Gọi API ───────────────────────────────────────────────────────────
  predictBtn.addEventListener("click", async () => {
    const file = imageInput.files[0];
    if (!file) {
      alert("Vui lòng chọn ảnh trước!");
      return;
    }

    setLoading("Đang kiểm tra ảnh...");
    const check = await clientValidate(file);
    if (!check.ok) {
      hideLoading();
      alert(`⚠️ ${check.msg}`);
      return;
    }

    setLoading("AI đang phân tích hình ảnh...");
    resultCard.classList.add("hidden");

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(API_URL, { method: "POST", body: formData });
      if (!response.ok) throw new Error(`Lỗi server: ${response.status}`);

      const data = await response.json();
      hideLoading();
      handleResponse(data);
    } catch (err) {
      hideLoading();
      console.error(err);
      alert(
        "Không kết nối được đến server. Vui lòng kiểm tra backend đang chạy tại cổng 8000.",
      );
    }
  });

  // ── Xử lý response từ backend ─────────────────────────────────────────
  function handleResponse(data) {
    if (data.status === "skipped") {
      let msg = `⚠️ ${data.message}`;
      if (data.reason === "unsupported_species") {
        msg += `\n\nHệ thống chỉ hỗ trợ: Ớt chuông, Khoai tây, Cà chua.`;
      }
      alert(msg);
      return;
    }

    if (data.status === "uncertain") {
      alert(
        `⚠️ Độ tin cậy thấp (${data.confidence}%)\n\n${data.message}\n\n` +
          `Gợi ý nhận diện tốt nhất:\n` +
          data.top_predictions
            .map((p, i) => `${i + 1}. ${p.class} — ${p.confidence}%`)
            .join("\n"),
      );
      return;
    }

    renderResult(data);
  }

  // ── Render kết quả ────────────────────────────────────────────────────
  function renderResult(data) {
    diseaseName.textContent = data.display_name || data.predicted_class;
    confidenceEl.textContent = data.confidence_label;
    descriptionEl.textContent = data.description;

    adviceList.innerHTML = "";
    (data.advice || []).forEach((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      adviceList.appendChild(li);
    });

    medicineList.innerHTML = "";
    const treatments = data.treatments || [];

    if (data.is_healthy || treatments.length === 0) {
      medicineSection.style.display = "none";
    } else {
      medicineSection.style.display = "block";
      treatments.forEach((med) => {
        const card = document.createElement("div");
        card.className = "medicine-card";
        card.innerHTML = `
          <div class="medicine-header">
            <img
              src="${med.img}"
              alt="${med.name}"
              class="medicine-img"
              onerror="this.src='https://placehold.co/80x80?text=Ảnh'"
            />
            <div class="medicine-info">
              <h5>${med.name}</h5>
              <p class="price">${med.price}</p>
              <p class="medicine-desc">${med.desc}</p>
            </div>
          </div>`;
        medicineList.appendChild(card);
      });
    }

    renderTopPredictions(data.top_predictions);

    resultCard.classList.remove("hidden");
    setTimeout(
      () => resultCard.scrollIntoView({ behavior: "smooth", block: "start" }),
      100,
    );
  }

  // ── Top-3 predictions ────────────────────────────────────────────────
  function renderTopPredictions(topPreds) {
    let topEl = document.getElementById("topPredictions");
    if (!topEl) {
      topEl = document.createElement("div");
      topEl.id = "topPredictions";
      topEl.className = "top-predictions";
      resultCard.querySelector(".result-content").appendChild(topEl);
    }

    if (!topPreds || topPreds.length === 0) {
      topEl.innerHTML = "";
      return;
    }

    topEl.innerHTML = `
      <h4>📈 Top 3 dự đoán</h4>
      <ul>
        ${topPreds
          .map(
            (p, i) => `
          <li>
            <span class="rank">${i + 1}</span>
            <span class="top-class">${p.class}</span>
            <span class="top-conf">${p.confidence}</span>
          </li>`,
          )
          .join("")}
      </ul>`;
  }

  // ── Auto-play videos ──────────────────────────────────────────────────
  document
    .querySelectorAll(".step-video video, .feature-video video")
    .forEach((v) => {
      v.play().catch(() => {});
    });

  // Ẩn phần thuốc khi khởi động
  medicineSection.style.display = "none";
});
