import {Sandbox} from '@vercel/sandbox';
import {createLauncher} from '../lib/launcher.js';
export default {fetch:createLauncher({getSandbox:opts=>Sandbox.get(opts)})};
