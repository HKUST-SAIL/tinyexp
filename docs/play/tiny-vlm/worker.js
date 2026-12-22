import {load} from '../transformer.js';
import {loadModel} from './model.js';

load().then(loadModel).then(predict => {
  self.onmessage = ({data: {id, pixels}}) => postMessage({id, answers: predict(pixels).answers});
  postMessage({ready: true});
}).catch(() => postMessage({error: true}));
