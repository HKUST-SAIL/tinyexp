import {load} from '../transformer.js';
import {loadModel} from './model.js';

load().then(loadModel).then(({alphabet, predict}) => {
  function complete(prompt, step) {
    let word = '';
    while (word.length < 16) {
      const {probabilities} = predict({text: prompt + word, step, context: 64, temperature: 1});
      const next = alphabet[probabilities.indexOf(Math.max(...probabilities))];
      if (!/[a-z]/i.test(next)) break;
      word += next;
    }
    return word;
  }
  self.onmessage = ({data}) => postMessage({early: complete(data, 750), final: complete(data, 1500)});
  postMessage({ready: true});
}).catch(() => postMessage({error: true}));
