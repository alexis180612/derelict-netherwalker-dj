"use strict";
// Draw the original cover art locally before connecting to YouTube.
function portada() {
    const ctx = document.getElementById("portada").getContext("2d");
    let semilla = 1889;
    const azar = () => (semilla = (semilla*16807)%2147483647)/2147483647;
    const rect = (x,y,w,h,color) => { ctx.fillStyle=color; ctx.fillRect(x,y,w,h); };
    const poligono = (puntos,color) => {
        ctx.beginPath();
        for (const [x,y] of puntos) ctx.lineTo(x,y);
        ctx.closePath(); ctx.fillStyle=color; ctx.fill();
    };
    const disco = (x,y,r,color) => {
        ctx.beginPath(); ctx.arc(x,y,r,0,Math.PI*2); ctx.fillStyle=color; ctx.fill();
    };
    const cielo = ctx.createRadialGradient(697,308,8,697,310,746);
    ["#dae6ca","#8cbeb1","#315766","#172c3c","#101e30"].forEach((c,i)=>cielo.addColorStop(i/4,c));
    rect(0,0,1280,720,cielo);
    for (let i=0;i<670;i++) disco(1280*azar(),410*azar(),azar()*1.55,"#f8ffe499");
    for (const r of [200,203,252]) {
        ctx.beginPath(); ctx.arc(697,304,r,0,Math.PI*2);
        ctx.strokeStyle="#f4deb566"; ctx.stroke();
    }
    disco(697,304,148,"#f9e5b8");
    for (let i=0;i<50;i++) {
        const x=azar()*1280,y=165+azar()*210;
        poligono([[x-azar()*250,y+2],[x,y-azar()*12],[x+azar()*260,y]],"#b4d5c02d");
    }
    function pino(x,y,h,color) {
        rect(x-h/67,y-h*.83,h/33,h*.84,color);
        for(let j=0;j<6;j++){
            const nivel=y-h+h*j*.11, w=h*(.04+j*.025);
            poligono([[x,nivel],[x+w,nivel+h*.31],[x,nivel+h*.24],[x-w,nivel+h*.31]],color);
        }
    }
    for (let k=0;k<3;k++) {
        const color=["#4d8184","#2b5a68","#1a404e"][k], puntos=[];
        for(let x=-16;x<1320;x+=8){
            const y=407+k*56-Math.pow(Math.abs(x-640)/7,.99)
                +Math.cos(x/87+3*k)*44+Math.sin(x/30+k)*19+azar()*18;
            puntos.push([x,y]);
            if (k) pino(x,y+12,azar()*k*26,color);
        }
        poligono([...puntos,[1320,580],[0,580]],color);
    }
    const piedra="#183641";
    poligono([[285,557],[401,494],[460,493],[489,434],[544,426],[570,356],[674,354],[751,409],
        [774,451],[824,460],[879,501],[1060,557]],piedra);
    function torre(x,y,w,alto) {
        rect(x-w/2,y,w,450-y,piedra);
        poligono([[x-w*.67,y+1],[x,y-alto],[x+w*.67,y+1]],piedra);
        rect(x-1,y-alto-17,2,24,piedra);
        rect(x-w/2-3,y,w+6,8,"#102939");
        rect(x+w*.2,y+9,w*.3,445-y,"#24505a");
        for(let i=y+19;i<403;i+=25) {
            for(let j=0;j<2;j++) if(azar()>.36) rect(x-w*.26+j*w*.41,i,w*.09,10,"#f0c789");
        }
    }
    torre(591,304,54,74); torre(676,314,43,65);
    torre(631,238,47,117); torre(566,348,48,47); torre(718,357,28,58);
    rect(538,387,192,40,piedra);
    for(let i=0;i<15;i++) rect(538+i*13,378,7,13,piedra);
    for (let i=0;i<160;i++) {
        const x=335+azar()*570;
        pino(x,459+Math.abs(620-x)*.37,azar()*75,"#112b38");
    }
    const agua = ctx.createLinearGradient(0,530,0,720);
    agua.addColorStop(0,"#497680"); agua.addColorStop(1,"#102e40");
    rect(0,533,1280,200,agua);
    for(let i=0;i<900;i++) {
        const y=azar()*195,x=azar()*1280;
        rect(x,534+y,2+azar()*60,azar()*3,Math.abs(x-669)<azar()*(60+y*.6) ? "#f1d9a2a3" : "#b1e3d333");
    }
    for(let lado=0;lado<2;lado++) {
        ctx.save(); if(lado){ctx.translate(1280,0);ctx.scale(-1,1);}
        for (let k=0;k<2;k++){
            const c=k?"#081723":"#102936";
            poligono([[0,345+k*108],[546,575+k*118],[0,629+k*149]],c);
            for(let j=0;j<90;j++){
                const x=azar()*482;
                pino(x,386+x*.37+k*112,(538-x)*(.09+azar()*.61),c);
            }
        }
        ctx.restore();
    }
    for(let i=0;i<34000;i++) rect(azar()*1280,azar()*720,1.4,1.4,azar()>.5?"#d4ebd616":"#0c182c16");
}
portada();
