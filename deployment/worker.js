// All inference runs in a dedicated worker. Assets are served from this Space.
// build.py prepends ONNX Runtime and OpenCV so no importScripts request is needed.
ort.env.wasm.numThreads = 1;
function asset(name) {
  return new Promise((resolve,reject) => {
    const {port1,port2} = new MessageChannel();
    port1.onmessage = ({data}) => {
      port1.close();
      if (data.error) reject(Error(data.error));
      else resolve(new Response(data.bytes));
    };
    postMessage({asset:name,port:port2},[port2]);
  });
}
async function initialize() {
  self.cv = await self.cv;
  const stem = "ort-wasm-simd-threaded";
  const [module, wasm] = await Promise.all([asset(stem+".mjs"),asset(stem+".wasm")]);
  const binary = new Uint8Array(await wasm.arrayBuffer());
  if (binary[0]!==0 || binary[1]!==97 || binary[2]!==115 || binary[3]!==109)
    throw Error(stem+".wasm is missing or invalid. Check the uploaded binary.");
  ort.env.wasm.wasmBinary = binary;
  ort.env.wasm.wasmPaths = {mjs: URL.createObjectURL(new Blob([await module.blob()], {type:"text/javascript"}))};
}
let ready;
const sessions = new Map();
const labels = {};
async function session(key) {
  if (!sessions.has(key)) {
    postMessage({progress:"Loading " + key + " model…"});
    const file = key + ".onnx";
    const response = await asset(file);
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (bytes.length < 1000000) throw Error(file + " is incomplete. Check the uploaded file size.");
    const net = await ort.InferenceSession.create(bytes, {executionProviders:["wasm"]});
    sessions.set(key, net);
  }
  return sessions.get(key);
}

// Track native OpenCV allocations, including temporary matrices on error paths.
function usingMats(fn) {
  const allocated = [];
  const keep = (value = new cv.Mat()) => { allocated.push(value); return value; };
  try { return fn(keep); }
  finally { for (const item of allocated.reverse()) item.delete(); }
}

function overlap([x,y,r,b], [l,t,u,v]) {
  const common = Math.max(0, Math.min(r,u)-Math.max(x,l)) * Math.max(0, Math.min(b,v)-Math.max(y,t));
  return common / Math.max(1, (r-x)*(b-y)+(u-l)*(v-t)-common);
}

async function detect(image) {
  const net = await session("yolov8n");
  const {width, height} = image;
  const scale = 640 / Math.max(width,height);
  const w = Math.max(1,Math.round(width*scale)), h = Math.max(1,Math.round(height*scale));
  const left = (640-w)>>1, top = (640-h)>>1;
  const plane = 640*640;
  const pixels = new Float32Array(plane*3).fill(114/255);
  usingMats(keep => {
    const resized = keep();
    cv.resize(keep(cv.matFromImageData(image)), resized, new cv.Size(w,h));
    const data = resized.data;
    for (let y=0; y<h; y++) for (let x=0; x<w; x++) {
      const pos = (y+top)*640+x+left;
      for (let c=0; c<3; c++) pixels[pos+c*plane] = data[4*(y*w+x)+c]/255;
    }
  });
  const result = await net.run({[net.inputNames[0]]:new ort.Tensor("float32",pixels,[1,3,640,640])});
  const {data, dims} = result[net.outputNames[0]];
  const n = dims[2], proposals = [], selected = [];
  const px = x => Math.max(0,Math.min(width,Math.round((x-left)/scale)));
  const py = y => Math.max(0,Math.min(height,Math.round((y-top)/scale)));
  for (let i=0; i<n; i++) {
    const score = Math.max(data[6*n+i],data[11*n+i]);
    if (score < .30) continue;
    const x=data[i], y=data[n+i], dx=data[2*n+i]/2, dy=data[3*n+i]/2;
    const box = [px(x-dx),py(y-dy),px(x+dx),py(y+dy)];
    if (box[2]>box[0] && box[3]>box[1]) proposals.push({box,score});
  }
  for (const item of proposals.sort((a,b)=>b.score-a.score)) {
    if (selected.every(other=>overlap(item.box,other.box)<.45)) selected.push(item);
  }
  return selected.filter(({box:[x,y,r,b]})=>r-x>=32 && b-y>=32);
}

function preview(mat) {
  const channels = mat.channels(), data = mat.data;
  const out = new ImageData(mat.cols, mat.rows);
  for (let i=0; i<mat.rows*mat.cols; i++) {
    for (let c=0; c<3; c++) out.data[4*i+c] = data[channels*i+(channels===1?0:c)];
    out.data[4*i+3] = 255;
  }
  return out;
}

function classical(crop) {
  return usingMats(keep => {
    const small=keep(), rgb=keep(), gray=keep(), blur=keep(), edges=keep(), hsv=keep();
    cv.resize(keep(cv.matFromImageData(crop)),small,new cv.Size(128,96));
    cv.cvtColor(small,rgb,cv.COLOR_RGBA2RGB);
    cv.cvtColor(rgb,gray,cv.COLOR_RGB2GRAY);
    cv.cvtColor(rgb,hsv,cv.COLOR_RGB2HSV);
    cv.GaussianBlur(gray,blur,new cv.Size(5,5),0);
    cv.Canny(blur,edges,50,140);
    const contours=keep(new cv.MatVector()), outlines=keep(rgb.clone());
    cv.findContours(edges,contours,keep(),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE);
    cv.drawContours(outlines,contours,-1,new cv.Scalar(0,255,180,255),1);
    const features = new Float32Array(884);
    const color=hsv.data, count=128*96;
    for (let i=0; i<color.length; i+=3) {
      features[Math.floor(color[i]/15)*16+(color[i+1]>>6)*4+(color[i+2]>>6)]++;
    }
    for (let i=0; i<192; i++) features[i]/=count;

    const texture=keep(new cv.Mat(94,126,cv.CV_8UC1)), codes=texture.data, g=gray.data;
    const offsets=[-129,-128,-127,1,129,128,127,-1];
    let pos=0;
    for (let y=1; y<95; y++) for (let x=1; x<127; x++) {
      const i=y*128+x;
      let code=0;
      for (let b=0; b<8; b++) if (g[i+offsets[b]]>=g[i]) code |= 1<<b;
      codes[pos++]=code;
      features[192+code]++;
    }
    for (let i=192; i<448; i++) features[i]/=codes.length;

    const gx=keep(), gy=keep(), magnitude=keep(), angle=keep();
    cv.Sobel(gray,gx,cv.CV_32F,1,0);
    cv.Sobel(gray,gy,cv.CV_32F,0,1);
    cv.cartToPolar(gx,gy,magnitude,angle,true);
    const m=magnitude.data32F, a=angle.data32F;
    const hog=keep(new cv.Mat(6,72,cv.CV_8UC1)), display=hog.data;
    for (let y=0; y<96; y++) for (let x=0; x<128; x++) {
      const i=y*128+x, cell=(y>>4)*8+(x>>4);
      features[448+9*cell+Math.floor((a[i]%180)/20)] += m[i];
    }
    for (let i=448; i<880; i+=9) {
      const norm=Math.hypot(...features.subarray(i,i+9))+1e-6;
      for (let j=i; j<i+9; j++) display[j-448]=255*(features[j]/=norm);
    }
    let largest=0;
    for (let i=0; i<contours.size(); i++) {
      const contour=contours.get(i);
      try { largest=Math.max(largest,cv.contourArea(contour)); }
      finally { contour.delete(); }
    }
    features.set([crop.width/crop.height,contours.size(),cv.countNonZero(edges)/count,largest/count],880);
    return {features,views:{"Grayscale":preview(gray),"Gaussian blur":preview(blur),
      "Edges":preview(edges),"Contours":preview(outlines),"Local texture":preview(texture),"HOG cells":preview(hog)}};
  });
}

// Antialiased bicubic resampling, matching the 224x224 PIL preprocessing.
function weights(size) {
  const scale=size/224, radius=Math.max(1,scale);
  return Array.from({length:224},(_,i)=>{
    const center=(i+.5)*scale-.5, taps=[];
    let sum=0;
    for (let j=Math.max(0,Math.ceil(center-2*radius)); j<=Math.min(size-1,center+2*radius); j++) {
      const x=Math.abs(j-center)/radius;
      const v=x<1 ? 1+x*x*(1.5*x-2.5) : 2+x*(-4+x*(2.5-.5*x));
      taps.push([j,v]); sum+=v;
    }
    return taps.map(([j,v])=>[j,v/sum]);
  });
}

function normalize({data,width,height}) {
  const xs=weights(width), ys=weights(height);
  const row=new Uint8ClampedArray(height*224*3), pixels=new Float32Array(3*224*224);
  const mean=[.485,.456,.406], std=[.229,.224,.225];
  for (let y=0; y<height; y++) for (let x=0; x<224; x++) for (let c=0;c<3;c++) {
    let value=0;
    for (const [j,w] of xs[x]) value+=w*data[(y*width+j)*4+c];
    row[(y*224+x)*3+c]=Math.round(value);
  }
  for (let y=0; y<224; y++) for (let x=0; x<224; x++) for (let c=0;c<3;c++) {
    let value=0;
    for (const [j,w] of ys[y]) value+=w*row[(j*224+x)*3+c];
    pixels[(c*224+y)*224+x]=(Math.max(0,Math.min(255,Math.round(value)))/255-mean[c])/std[c];
  }
  return new ort.Tensor("float32",pixels,[1,3,224,224]);
}

async function analyze(blob, keys) {
  if (!ready) postMessage({progress:"Loading browser runtime…"});
  await (ready ??= initialize().catch(error => { ready = null; throw error; }));
  const start=performance.now();
  const bitmap=await createImageBitmap(blob);
  const scale=Math.min(1,1800/Math.max(bitmap.width,bitmap.height));
  const width=Math.max(1,Math.round(bitmap.width*scale)), height=Math.max(1,Math.round(bitmap.height*scale));
  const canvas=new OffscreenCanvas(width,height), ctx=canvas.getContext("2d",{willReadFrequently:true});
  try {
    if (bitmap.width*bitmap.height>32000000) throw Error("Choose a photo under 32 megapixels.");
    ctx.drawImage(bitmap,0,0,width,height);
  } finally { bitmap.close(); }
  const boxes=await detect(ctx.getImageData(0,0,width,height));
  const cars=[];
  for (const {box:[x,y,r,b],score} of boxes) {
    const crop=ctx.getImageData(x,y,r-x,b-y);
    const {features,views}=classical(crop);
    const inputs={image:normalize(crop),features:new ort.Tensor("float32",features,[1,884])};
    const byDataset={};
    for (const key of keys) {
      const net=await session(key);
      labels[key] ??= await (await asset(key+".json")).json();
      const outputs=await net.run(inputs);
      byDataset[key]={};
      for (const [name,tensor] of Object.entries(outputs)) {
        byDataset[key][name]=labels[key].map((label,i)=>[label,tensor.data[i]])
          .sort((a,b)=>b[1]-a[1]).slice(0,5);
      }
    }
    cars.push({box:[x/width,y/height,(r-x)/width,(b-y)/height],score,views,
      features:features.length,matches:byDataset[keys[0]],byDataset:keys.length>1?byDataset:undefined});
  }
  return {cars,image:await canvas.convertToBlob({type:"image/jpeg",quality:.94}),seconds:(performance.now()-start)/1000};
}

self.onmessage=async ({data:{blob,keys}})=>{
  try { postMessage({result:await analyze(blob,keys)}); }
  catch (err) {
    console.error(err);
    postMessage({error:err.message || "Browser analysis failed. Try a smaller photo or reload."});
  }
};
// MotorScope worker v4
