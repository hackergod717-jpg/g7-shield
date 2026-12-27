/* G7 Shield "learned" mode: a real generative language model
   (Qwen2.5-0.5B-Instruct, Apache-2.0, ONNX export by onnx-community)
   running entirely in the visitor's browser via Transformers.js.
   Unlike the fast classifier mode, this model generates its own
   answers and can respond to questions it was never explicitly
   taught. First load downloads ~460 MB once, then it is cached. */
(function (global) {
  "use strict";

  var MODEL_ID = "onnx-community/Qwen2.5-0.5B-Instruct";
  var CDN = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/+esm";
  var generator = null;
  var loading = null;
  var history = [];

  var SYSTEM_PROMPT =
    "أنت G7 Shield، مساعد ذكاء اصطناعي. " +
    "أجب بالعربية، وبلهجة عراقية خفيفة إذا سألك المستخدم بها. " +
    "اشرح بوضوح وبخطوات عملية، وكن دقيقاً: إذا لم تكن متأكداً قل ذلك. " +
    "تستطيع الإجابة عن أي سؤال. " +
    "لا تساعد في اختراق حسابات الآخرين أو سرقة كلمات المرور أو صناعة الفيروسات أو التجسس؛ " +
    "بدلاً من ذلك اشرح كيف يحمي الإنسان نفسه أو يتعلم المجال قانونياً.";

  function load(onProgress) {
    if (generator) return Promise.resolve(generator);
    if (loading) return loading;
    loading = (async function () {
      var tf = await import(CDN);
      var progress = {};
      function progressCallback(p) {
        if (p && p.file && typeof p.loaded === "number" && p.total) {
          progress[p.file] = {loaded: p.loaded, total: p.total};
          var loaded = 0, total = 0;
          Object.keys(progress).forEach(function (k) {
            loaded += progress[k].loaded; total += progress[k].total;
          });
          if (onProgress && total > 0)
            onProgress(Math.min(100, Math.round(loaded / total * 100)));
        }
      }
      var attempts = [];
      if (global.navigator && navigator.gpu) {
        try {
          var adapter = await navigator.gpu.requestAdapter();
          if (adapter) attempts.push({device: "webgpu", dtype: "q4f16"});
        } catch (e) { /* no usable GPU adapter; WASM only */ }
      }
      attempts.push({device: "wasm", dtype: "q8"});
      var lastError = null;
      for (var i = 0; i < attempts.length; i++) {
        try {
          generator = await tf.pipeline("text-generation", MODEL_ID, {
            device: attempts[i].device,
            dtype: attempts[i].dtype,
            progress_callback: progressCallback
          });
          generator._tf = tf;
          generator._device = attempts[i].device;
          return generator;
        } catch (e) { lastError = e; }
      }
      loading = null;
      throw lastError || new Error("model load failed");
    })();
    return loading;
  }

  async function chat(question, onToken) {
    var gen = await load();
    var tf = gen._tf;
    var messages = [{role: "system", content: SYSTEM_PROMPT}]
      .concat(history.slice(-6))
      .concat([{role: "user", content: question}]);
    var answer = "";
    var streamer = new tf.TextStreamer(gen.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: function (chunk) {
        answer += chunk;
        if (onToken) onToken(answer);
      }
    });
    var output = await gen(messages, {
      max_new_tokens: 320,
      temperature: 0.7,
      top_p: 0.9,
      do_sample: true,
      repetition_penalty: 1.1,
      streamer: streamer
    });
    if (!answer && output && output[0] && output[0].generated_text) {
      var gt = output[0].generated_text;
      answer = Array.isArray(gt) ? gt[gt.length - 1].content : String(gt);
      if (onToken) onToken(answer);
    }
    history.push({role: "user", content: question});
    history.push({role: "assistant", content: answer});
    return answer;
  }

  global.G7LLM = {
    load: load,
    chat: chat,
    isLoaded: function () { return !!generator; },
    device: function () { return generator ? generator._device : null; }
  };
})(typeof window !== "undefined" ? window : globalThis);
