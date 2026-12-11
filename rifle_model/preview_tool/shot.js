const {chromium}=require('playwright');
(async()=>{
  const b=await chromium.launch({args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
  const shots=[
    ['side',1600,560,'0,0,1.0,0,0,0,40'],
    ['angle',1600,700,'-0.62,0.24,0.78,-0.13,0.0,0,34'],
    ['closeup',1400,900,'-0.12,0.10,0.34,0.02,0.04,0,40'],
  ];
  const errs=[];
  for(const [n,w,h,cam] of shots){
    const pg=await b.newPage({viewport:{width:w,height:h}});
    pg.on('console',m=>{if(m.type()==='error')errs.push(m.text())});
    pg.on('pageerror',e=>errs.push(String(e)));
    await pg.goto(`http://localhost:8765/index.html?w=${w}&h=${h}&cam=${cam}`);
    await pg.waitForFunction(()=>window.done||window.err,null,{timeout:120000});
    console.log(n, await pg.evaluate(()=>window.err||window.names.join(' ')));
    await pg.screenshot({path:`/home/user/-/rifle_model/preview_${n}.png`});
  }
  console.log('errors:',errs.length,errs.slice(0,5));
  await b.close();
})();
