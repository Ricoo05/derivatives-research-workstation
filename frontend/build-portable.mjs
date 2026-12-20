// WebAssembly build for workstations that require signed native tools.
import {build} from 'esbuild-wasm';
import {mkdir,copyFile,readFile,writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
process.chdir(fileURLToPath(new URL('.',import.meta.url)));
await mkdir('dist/assets',{recursive:true});
await copyFile('node_modules/plotly.js-dist-min/plotly.min.js','dist/assets/plotly.min.js');
await build({absWorkingDir:process.cwd(),entryPoints:['./src/main.tsx'],outdir:'dist/assets',bundle:true,minify:true,jsx:'automatic',
 define:{'process.env.NODE_ENV':'"production"'},loader:{'.woff2':'file','.woff':'file','.ttf':'file'},
 plugins:[{name:'local-chart-library',setup(build){
 build.onResolve({filter:/plotly\.min\.js\?url$/},()=>({path:'plotly',namespace:'local-url'}));
 build.onLoad({filter:/.*/,namespace:'local-url'},()=>({contents:"export default '/assets/plotly.min.js'"}))
 }}]});
const html=(await readFile('index.html','utf8')).replace('/src/main.tsx','/assets/main.js').replace('</head>','<link rel="stylesheet" href="/assets/main.css"></head>');
await writeFile('dist/index.html',html);
