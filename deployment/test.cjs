const fs = require('node:fs'), http=require('node:http'), path=require('node:path');
const assert=require('node:assert/strict');
const {chromium}=require('playwright-core');
const dir=process.env.MOTORSCOPE_SITE || path.join(__dirname,'dist');
const packed = process.argv.includes('--packed');
const server=http.createServer((req,res)=>{
  const filename=path.basename(req.url)||'index.html';
  if (packed && /^(worker\.js|.*\.(onnx|wasm))$/.test(filename)) return res.writeHead(502).end();
  if (/\.(mjs|wasm|onnx|json)$/.test(filename) && !req.headers['x-page-fetch'])
    return res.writeHead(401).end();
  if (['ort.wasm.min.js','opencv.js'].includes(filename)) return res.writeHead(404).end();
  const file=packed && (filename==='dashboard.js'||filename.startsWith('ms-'))
    ? path.join(__dirname,'upload-fix',filename) : path.join(dir,filename);
  if (!fs.existsSync(file) || !fs.statSync(file).isFile()) return res.writeHead(404).end();
  res.setHeader('X-Content-Type-Options','nosniff');
  res.setHeader('Content-Type',filename==='worker.js'?'application/octet-stream':
    ({js:'text/javascript',css:'text/css',html:'text/html',jpg:'image/jpeg'})[filename.split('.').pop()]||'application/octet-stream');
  fs.createReadStream(file).pipe(res);
});
async function test(){
  const browser=await chromium.launch({channel:'chrome',headless:true});
  try {
    const page=await browser.newPage();
    // Simulate a private host that authorizes downloads only from the main page.
    await page.addInitScript(()=>{
      const original=window.fetch;
      window.fetch=(input,options={})=>original(input,{...options,headers:{'x-page-fetch':'1'}});
    });
    const origin='http://127.0.0.1:'+server.address().port;
    const unexpected=[];
    page.on('response',r=>{if(r.status()>=400) unexpected.push(r.url());});
    page.on('request',r=>{if(r.method()!=='GET'||(r.url().startsWith('http')&&!r.url().startsWith(origin+'/'))) unexpected.push(r.url());});
    page.on('pageerror',e=>console.log(e.message));
    page.on('console',m=>{if(m.type()==='error') console.log(m.text().slice(0,500));});
    async function check(label){
      await page.waitForFunction(()=>!pending && (result||document.querySelector('#notice').textContent),null,{timeout:90000});
      const ranks=await page.evaluate(()=>result?.cars.map(c=>Object.fromEntries(Object.entries(c.matches).map(([k,v])=>[k,v[0]]))));
      console.log(label,ranks?.[0]);
      assert.ok(ranks?.length,await page.locator('#notice').textContent());
      assert.ok(ranks[0].Hybrid[0].includes(label));
      assert.equal(await page.locator('.candidate').count(),5);
    }
    await page.goto(origin);
    await check('Windsor');
    await page.selectOption('#dataset','stanford');
    await check('Audi');
    await page.selectOption('#dataset','both');
    await check('Windsor');
    assert.equal(await page.locator('.pair strong').count(),2);
    await page.setInputFiles('#file',path.join(dir,'stanford.jpg'));
    await page.waitForSelector('.candidate');
    assert.match(await page.locator('.pair strong').last().textContent(),/Audi/);
    await page.click('#showAll');
    await page.waitForSelector('#processing .tile');
    assert.equal(await page.locator('#processing .tile').count(),7);
    await page.click('[data-tab=comparison]');
    await page.waitForSelector('#comparison table');
    assert.equal(await page.locator('#comparison table').count(),2);
    await page.setViewportSize({width:390,height:844});
    await page.click('[data-tab=recognition]');
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    const blank=await page.evaluate(()=>{
      const canvas=document.createElement('canvas');
      canvas.width=canvas.height=320;
      return canvas.toDataURL().split(',')[1];
    });
    await page.setInputFiles('#file',{name:'blank.png',mimeType:'image/png',buffer:Buffer.from(blank,'base64')});
    await page.waitForFunction(()=>document.querySelector('#matches').textContent.includes('No vehicle found'));
    assert.deepEqual(unexpected,[]);
    console.log('Passed browser checks');
  } finally {await browser.close();}
}
server.listen(0,'127.0.0.1',()=>test().catch(e=>{console.error(e);process.exitCode=1;}).finally(()=>server.close()));
