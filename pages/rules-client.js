let rules;
let rulesCallId = 0;
const pendingRules = new Map();

export function callRules(action, value) {
  if (!rules) {
    rules = new Worker("./rules-worker.js");
    rules.onmessage = ({ data }) => {
      const call = pendingRules.get(data.id);
      if (!call) return;
      pendingRules.delete(data.id);
      if (data.error) call.reject(new Error(data.error));
      else call.resolve(data.result);
    };
    rules.onerror = () => {
      for (const call of pendingRules.values()) {
        call.reject(new Error("Could not start the browser chess rules."));
      }
      pendingRules.clear();
      rules.terminate();
      rules = null;
    };
  }
  return new Promise((resolve, reject) => {
    const id = ++rulesCallId;
    pendingRules.set(id, { resolve, reject });
    rules.postMessage({ id, action, value });
  });
}

