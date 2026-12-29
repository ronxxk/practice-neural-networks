const $=id=>document.getElementById(id);
const classes=['plane','car','bird','cat','deer','dog','frog','horse','ship','truck'];
let model=null,imageFile=null,result=null,activeLayer='conv1',activeDense='fc1',activeView='maps',activeFlow=0;

function setStatus(message,kind=''){$('status').textContent=message;$('status').className='status '+kind}
function updateReady(){$('analyzeBtn').disabled=!(model&&imageFile)}

async function loadModelFromResponse(response,label='weights.json'){
  if(!response.ok) throw Error(`Could not read ${label} (HTTP ${response.status}).`);
  let data;
  try{data=await response.json()}catch{throw Error(`${label} is not valid JSON. Regenerate it with export_weights.py.`)}
  validateModel(data);
  model=data;
  $('weightsName').textContent=label;
  $('modelStatus').textContent='✓ Weights loaded';
  $('modelStatus').style.color='#70e0b5';
  updateReady();
}

async function autoLoadModel(){
  $('modelStatus').textContent='Loading ./weights.json…';
  try{
    const response=await fetch(new URL('weights.json',document.baseURI),{cache:'no-store'});
    await loadModelFromResponse(response,'weights.json (automatic)');
  }catch(err){
    model=null;
    $('weightsName').textContent='Automatic loading unavailable';
    $('modelStatus').textContent=`${err.message} Use Choose file to select weights.json, or check that it is beside index.html.`;
    $('modelStatus').style.color='#ff8c9a';
    updateReady();
    console.error('Automatic model loading failed:',err);
  }
}

$('weightsInput').addEventListener('change',async e=>{
  const file=e.target.files?.[0];
  if(!file)return;
  $('weightsName').textContent=file.name;
  $('modelStatus').textContent='Reading and validating parameters…';
  $('modelStatus').style.color='#f5c96b';
  try{
    const text=await file.text();
    const data=JSON.parse(text);
    validateModel(data);
    model=data;
    $('weightsName').textContent=file.name;
    $('modelStatus').textContent='✓ Weights loaded';
    $('modelStatus').style.color='#70e0b5';
  }catch(err){
    model=null;
    $('modelStatus').textContent=`Could not load ${file.name}: ${err.message}`;
    $('modelStatus').style.color='#ff8c9a';
    console.error('Manual model loading failed:',err);
  }finally{e.target.value='';updateReady()}
});

function expectArray(value,path,length){
  if(!Array.isArray(value))throw Error(`${path} must be an array.`);
  if(length!==undefined&&value.length!==length)throw Error(`${path} has ${value.length} entries; expected ${length}.`);
}
function validateModel(m){
  if(!m||typeof m!=='object')throw Error('The JSON root must be an object.');
  const groups=['conv1','bn1','conv2','bn2','fc1','fc2','fc3','fc4'];
  for(const key of groups)if(!m[key])throw Error(`Missing parameter group "${key}". Check that you used the matching export_weights.py.`);
  expectArray(m.conv1.weight,'conv1.weight',32);expectArray(m.conv1.bias,'conv1.bias',32);
  expectArray(m.conv2.weight,'conv2.weight',64);expectArray(m.conv2.bias,'conv2.bias',64);
  expectArray(m.bn1.weight,'bn1.weight',32);expectArray(m.bn1.bias,'bn1.bias',32);expectArray(m.bn1.running_mean,'bn1.running_mean',32);expectArray(m.bn1.running_var,'bn1.running_var',32);
  expectArray(m.bn2.weight,'bn2.weight',64);expectArray(m.bn2.bias,'bn2.bias',64);expectArray(m.bn2.running_mean,'bn2.running_mean',64);expectArray(m.bn2.running_var,'bn2.running_var',64);
  expectArray(m.fc1.weight,'fc1.weight',128);expectArray(m.fc1.bias,'fc1.bias',128);
  expectArray(m.fc2.weight,'fc2.weight',64);expectArray(m.fc2.bias,'fc2.bias',64);
  expectArray(m.fc3.weight,'fc3.weight',32);expectArray(m.fc3.bias,'fc3.bias',32);
  expectArray(m.fc4.weight,'fc4.weight',10);expectArray(m.fc4.bias,'fc4.bias',10);
  if(m.conv1.weight[0]?.length!==3||m.conv1.weight[0]?.[0]?.length!==5||m.conv1.weight[0]?.[0]?.[0]?.length!==5)throw Error('conv1.weight must have shape [32, 3, 5, 5].');
  if(m.conv2.weight[0]?.length!==32||m.conv2.weight[0]?.[0]?.length!==5||m.conv2.weight[0]?.[0]?.[0]?.length!==5)throw Error('conv2.weight must have shape [64, 32, 5, 5].');
  if(m.fc1.weight[0]?.length!==1600||m.fc2.weight[0]?.length!==128||m.fc3.weight[0]?.length!==64||m.fc4.weight[0]?.length!==32)throw Error('Fully connected weight dimensions do not match 1600→128→64→32→10.');
}

function setImageFile(file){
  if(!file)return;
  const allowed=['image/png','image/jpeg','image/webp'];
  if(!(allowed.includes(file.type)||(!file.type&&/\.(png|jpe?g|webp)$/i.test(file.name)))){
    setStatus('Unsupported file type. Choose a PNG, JPG or WEBP image.','error');
    return;
  }
  imageFile=file;
  $('imageName').textContent=file.name;
  setStatus('','success');
  updateReady();
}
$('imageInput').addEventListener('change',e=>setImageFile(e.target.files?.[0]));
const dz=$('dropzone');
['dragenter','dragover'].forEach(type=>dz.addEventListener(type,e=>{e.preventDefault();e.stopPropagation();dz.classList.add('dragover')}));
['dragleave','drop'].forEach(type=>dz.addEventListener(type,e=>{e.preventDefault();e.stopPropagation();dz.classList.remove('dragover')}));
dz.addEventListener('drop',e=>{
  const file=e.dataTransfer?.files?.[0];
  if(file)setImageFile(file);else setStatus('No file was detected in that drop. Try Browse images.','error');
});

$('analyzeBtn').addEventListener('click',async()=>{
  if(!model||!imageFile)return;
  $('analyzeBtn').disabled=true;$('analyzeBtn').textContent='Running…';
  setStatus('Running…');
  try{
    const input=await imageToTensor(imageFile);
    result=runCNN(input,model);renderAll();$('results').classList.remove('hidden');
    setStatus('','success');
    $('results').scrollIntoView({behavior:'smooth'});
  }catch(err){setStatus('Inference failed: '+err.message,'error');console.error(err)}
  finally{$('analyzeBtn').disabled=!(model&&imageFile);$('analyzeBtn').textContent='Run inference →'}
});

// Make the whole upload boxes clickable, not only the small buttons.
for(const [box,input] of [[dz,$('imageInput')],[document.querySelector('.file-control'),$('weightsInput')]])
  box.addEventListener('click',e=>{if(!e.target.closest('label,input'))input.click()});
// A file dropped just outside the box should not replace the page.
['dragover','drop'].forEach(type=>window.addEventListener(type,e=>e.preventDefault()));

autoLoadModel();
async function imageToTensor(file){const img=new Image(),url=URL.createObjectURL(file);try{await new Promise((ok,no)=>{img.onload=ok;img.onerror=()=>no(Error('Unable to decode image.'));img.src=url});const c=document.createElement('canvas');c.width=32;c.height=32;const ctx=c.getContext('2d',{willReadFrequently:true});ctx.drawImage(img,0,0,32,32);const d=ctx.getImageData(0,0,32,32).data,out=new Float32Array(3*32*32);for(let y=0;y<32;y++)for(let x=0;x<32;x++){const p=(y*32+x)*4,i=y*32+x;out[i]=(d[p]/255-.5)/.5;out[1024+i]=(d[p+1]/255-.5)/.5;out[2048+i]=(d[p+2]/255-.5)/.5}return out}finally{URL.revokeObjectURL(url)}}
function conv(input,inC,inH,inW,weights,bias,outC,k){const outH=inH-k+1,outW=inW-k+1,out=new Array(outC);for(let oc=0;oc<outC;oc++){const a=new Float32Array(outH*outW),w=weights[oc];for(let y=0;y<outH;y++)for(let x=0;x<outW;x++){let s=bias[oc];for(let ic=0;ic<inC;ic++){const iw=w[ic].flat(),base=ic*inH*inW+y*inW+x;for(let ky=0;ky<k;ky++)for(let kx=0;kx<k;kx++)s+=input[base+ky*inW+kx]*iw[ky*k+kx]}a[y*outW+x]=s}out[oc]=a}return{data:out,h:outH,w:outW}}
function batchRelu(t,bn){const {data,h,w}=t;for(let c=0;c<data.length;c++){const scale=bn.weight[c]/Math.sqrt(bn.running_var[c]+1e-5),shift=bn.bias[c]-bn.running_mean[c]*scale,a=data[c];for(let i=0;i<a.length;i++)a[i]=Math.max(0,a[i]*scale+shift)}return t}
function pool(t){const oh=t.h/2|0,ow=t.w/2|0,out=t.data.map(a=>{const b=new Float32Array(oh*ow);for(let y=0;y<oh;y++)for(let x=0;x<ow;x++){const i=(y*2)*t.w+x*2;b[y*ow+x]=Math.max(a[i],a[i+1],a[i+t.w],a[i+t.w+1])}return b});return{data:out,h:oh,w:ow}}
function dense(x,layer,relu=true){const out=new Float32Array(layer.weight.length);for(let o=0;o<out.length;o++){const w=layer.weight[o];let s=layer.bias[o];for(let i=0;i<x.length;i++)s+=x[i]*w[i];out[o]=relu?Math.max(0,s):s}return out}
function softmax(x){const m=Math.max(...x),e=x.map(v=>Math.exp(v-m)),sum=e.reduce((a,b)=>a+b,0);return e.map(v=>v/sum)}
function runCNN(input,m){const c1=batchRelu(conv(input,3,32,32,m.conv1.weight,m.conv1.bias,32,5),m.bn1);const p1=pool(c1);const c2=batchRelu(conv(p1.data.flatMap(a=>Array.from(a)),32,14,14,m.conv2.weight,m.conv2.bias,64,5),m.bn2);const p2=pool(c2);const flat=new Float32Array(1600);let q=0;for(const channel of p2.data)for(const v of channel)flat[q++]=v;const fc1=dense(flat,m.fc1),fc2=dense(fc1,m.fc2),fc3=dense(fc2,m.fc3),logits=dense(fc3,m.fc4,false),probs=softmax(Array.from(logits));let best=0;for(let i=1;i<10;i++)if(probs[i]>probs[best])best=i;return{prediction:classes[best],confidence:probs[best]*100,probabilities:probs.map(v=>v*100),activations:{conv1:c1,conv2:c2},dense:{fc1:Array.from(fc1),fc2:Array.from(fc2),fc3:Array.from(fc3),output:probs}}}
function renderAll(){const sorted=result.probabilities.map((v,i)=>({name:classes[i],v})).sort((a,b)=>b.v-a.v);$('prediction').textContent=result.prediction;$('confidence').textContent=result.confidence.toFixed(2)+'% confidence';$('probabilityList').innerHTML=sorted.map(x=>`<div class="prob-item"><div class="prob-top"><span>${x.name}</span><strong>${x.v.toFixed(2)}%</strong></div><div class="prob-track"><div class="prob-fill" style="width:${x.v}%"></div></div></div>`).join('');renderMaps();renderNeurons();renderFlow()}
document.querySelectorAll('.view-btn').forEach(b=>b.addEventListener('click',()=>{activeView=b.dataset.view;document.querySelectorAll('.view-btn').forEach(x=>x.classList.toggle('active',x===b));['maps','neurons','flow'].forEach(v=>$(`${v}View`).classList.toggle('hidden',v!==activeView))}));
document.querySelectorAll('.layer-btn').forEach(b=>b.addEventListener('click',()=>{activeLayer=b.dataset.layer;document.querySelectorAll('.layer-btn').forEach(x=>x.classList.toggle('active',x===b));renderMaps()}));
function stats(a){let min=Infinity,max=-Infinity,sum=0;for(const v of a){min=Math.min(min,v);max=Math.max(max,v);sum+=v}return{min,max,mean:sum/a.length}}
function heat(canvas,a,h,w){canvas.width=w;canvas.height=h;const ctx=canvas.getContext('2d'),im=ctx.createImageData(w,h),s=stats(a),range=s.max-s.min||1;for(let i=0;i<a.length;i++){const t=(a[i]-s.min)/range;let r,g,b;if(t<.5){const z=t*2;r=12+18*z;g=20+145*z;b=48+175*z}else{const z=(t-.5)*2;r=30+220*z;g=165+75*z;b=223-185*z}im.data[i*4]=r;im.data[i*4+1]=g;im.data[i*4+2]=b;im.data[i*4+3]=255}ctx.putImageData(im,0,0);return s}
function renderMaps(){const t=result.activations[activeLayer],grid=$('featureGrid');$('layerDescription').textContent=`${t.data.length} MAPS · ${t.h} × ${t.w} · AFTER BN + ReLU`;grid.innerHTML='';t.data.forEach((a,i)=>{const card=document.createElement('button');card.className='feature-card';card.type='button';const c=document.createElement('canvas');const s=heat(c,a,t.h,t.w);card.innerHTML=`<div class="feature-title"><span>FILTER ${String(i+1).padStart(2,'0')}</span><span>↗</span></div><div class="feature-stats"><span>μ ${s.mean.toFixed(2)}</span><span>max ${s.max.toFixed(2)}</span></div>`;card.prepend(c);card.addEventListener('click',()=>{grid.querySelectorAll('.feature-card').forEach(x=>x.classList.remove('selected'));card.classList.add('selected');const d=$('mapDetail');d.classList.remove('hidden');d.innerHTML='';const big=document.createElement('canvas');heat(big,a,t.h,t.w);const info=document.createElement('div');info.innerHTML=`<strong>${activeLayer.toUpperCase()} · FILTER ${i+1}</strong><p>Spatial size: ${t.h} × ${t.w}\nMinimum: ${s.min.toFixed(5)}\nMaximum: ${s.max.toFixed(5)}\nMean activation: ${s.mean.toFixed(5)}</p>`;d.append(big,info)});grid.append(card)})}
document.querySelectorAll('.dense-btn').forEach(b=>b.addEventListener('click',()=>{activeDense=b.dataset.dense;document.querySelectorAll('.dense-btn').forEach(x=>x.classList.toggle('active',x===b));renderNeurons()}));
function renderNeurons(){const a=result.dense[activeDense],grid=$('neuronGrid');$('denseDescription').textContent=activeDense==='output'?'SOFTMAX CLASS PROBABILITIES':'ACTIVATION VALUES AFTER ReLU';grid.innerHTML='';const max=Math.max(...a.map(Math.abs),1e-9);a.forEach((v,i)=>{const n=document.createElement('button');n.className='neuron';n.type='button';const strength=Math.max(0,Math.min(1,v/max));n.innerHTML=`<i class="neuron-dot" style="background:rgba(92,225,230,${.08+.9*strength});box-shadow:0 0 ${strength*12}px rgba(92,225,230,${strength*.45})"></i><span>N${String(i+1).padStart(3,'0')}</span><em>${v.toFixed(3)}</em>`;n.addEventListener('click',()=>{grid.querySelectorAll('.neuron').forEach(x=>x.classList.remove('selected'));n.classList.add('selected');$('neuronDetail').innerHTML=`<div class="mini-label">${activeDense.toUpperCase()} · NEURON ${i+1}</div><strong>${v.toFixed(7)}</strong><p>Activation value: ${v.toFixed(7)}<br>Layer width: ${a.length} neurons<br>Relative to layer maximum: ${(Math.max(0,v)/max*100).toFixed(2)}%</p>`});grid.append(n)})}
function renderFlow(){const steps=[['INPUT','RGB image','3 × 32 × 32',null],['CONV1','Conv + BN + ReLU','32 × 28 × 28',result.activations.conv1.data.length*result.activations.conv1.h*result.activations.conv1.w],['POOL1','Max pooling','32 × 14 × 14',null],['CONV2','Conv + BN + ReLU','64 × 10 × 10',result.activations.conv2.data.length*result.activations.conv2.h*result.activations.conv2.w],['POOL2','Max pooling','64 × 5 × 5',null],['FLATTEN','Feature vector','1600 values',1600],['FC1','Dense + ReLU','128 neurons',result.dense.fc1.length],['FC2','Dense + ReLU','64 neurons',result.dense.fc2.length],['FC3','Dense + ReLU','32 neurons',result.dense.fc3.length],['OUTPUT','Softmax','10 class scores',10]];const stepsEl=$('flowSteps');stepsEl.innerHTML='';steps.forEach((s,i)=>{const b=document.createElement('button');b.className='flow-step'+(i===activeFlow?' active':'');b.innerHTML=`<b>${String(i+1).padStart(2,'0')} · ${s[0]}</b><strong>${s[1]}</strong><small>${s[2]}</small>`;b.addEventListener('click',()=>{activeFlow=i;renderFlow()});stepsEl.append(b)});const s=steps[activeFlow];let values=null;if(activeFlow===1)values=result.activations.conv1.data.flatMap(a=>Array.from(a));if(activeFlow===3)values=result.activations.conv2.data.flatMap(a=>Array.from(a));if(activeFlow===6)values=result.dense.fc1;if(activeFlow===7)values=result.dense.fc2;if(activeFlow===8)values=result.dense.fc3;if(activeFlow===9)values=result.dense.output;let body=`<h3>${s[0]} · ${s[1]}</h3><p>Output dimensions: ${s[2]}.`;if(values){const st=stats(values);body+=`<br>Activation count: ${values.length.toLocaleString()} · Minimum: ${st.min.toFixed(4)} · Maximum: ${st.max.toFixed(4)} · Mean: ${st.mean.toFixed(4)}</p><div class="flow-meter"><span style="width:${Math.max(1,Math.min(100,st.mean/(st.max||1)*100))}%"></span></div>`}else body+='</p>';$('flowDetail').innerHTML=body}
