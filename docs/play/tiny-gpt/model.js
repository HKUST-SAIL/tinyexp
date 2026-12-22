import {tensors, decode, softmax} from '../transformer.js';

export function loadModel(buffer) {
  const {weights, metadata: {alphabet}} = tensors(buffer);
  const stages = {};
  for (const [name, weight] of Object.entries(weights)) {
    const [step, ...path] = name.split('.');
    (stages[step] ??= {})[path.join('.')] = weight;
  }
  function predict({text, context, step, temperature}) {
    const history = text.slice(-64);
    const window = history.slice(-context);
    const ids = Array.from(window, char => alphabet.indexOf(char));
    const heads = [];
    const logits = decode(stages[step], ids, history.length - ids.length, [], heads);
    return {window, heads, probabilities: softmax(logits, temperature)};
  }
  return {alphabet, predict};
}
