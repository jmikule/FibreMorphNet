#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SHA256-locked G1-only diameter selection-bias correction.

Unweighted exported NMS 1px x 1deg joint -> geometric projected-length
conversion ONCE -> measured length marginal by diameter -> frozen G1(30)
-> corrected *1D diameter distribution ONLY*.

Observed axial orientation is the projected-length marginal before G1.
The numerical reference and fitted parameters are checked by SHA256.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from .fibremorphnet_gam_portable import load_portable_g1_model, STORAGE_FORMAT

HERE = Path(__file__).resolve().parent
MODEL_FILENAME = "measurabilityBiasCorrectionGAM.npz"
REFERENCE_FILENAME = "scientific_reference_embedded"
EXPECTED_MODEL_SHA256 = "16f3fa5e2e873ad5763b465c3614da03bf9a1e7c490b58a86260580139205cd2"
EXPECTED_SOURCE_SHA256 = "ff3059a1f2a9209fc99d291d193b72e59aff0277a804df6a7e34ab7d21585415"
EXPECTED_FORMAT = "GAM_LENGTH_FIRST_G1_30_ONLY_v01"
EXPECTED_SELECTION = "LENGTH_G1_ONLY"
NUMERICAL_SHAPE_EPS = 1e-12
MEAS_KEY = "Hmeas_paired_dtheta_count_1px_1deg"
TARGET_KEY = "H3D_paired_dtheta_length_1px_1deg"

EXPECTED_G1_TARGET_SMOOTHING = 0.0003
EXPECTED_G1_PENALTY = 0.0007

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def _prob(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all() or np.any(x < 0) or x.sum() <= 0:
        raise ValueError("A nonnegative nonempty 1D histogram is required")
    return x/x.sum()


_EMBEDDED_REFERENCE_B85 = (
    'c-qXpd3V}a(m4FTKZTk;JqTN1z@a-'
    'PQGV^%PU16;leXQ{nTO%%$VeEqK_U`(N#4w7e`~p`5ZIZSXX!H&BkA6{d+oRC#~*f=MZSBLq`Pr?>&zb(lPula`q61_H=R)yCFynFSuV!S=lEu'
    ';R;ztDJ8oWF9-JK=oWf7%^7!J?xoto1J8zFayg$A?|9kVz$vM1xe|&K9`}x7^lhc#SzdLUa-nX{4E+<Lh#P{<!PiAqta29c~D4e@VyqLtfvn-'
    '%B2Yxy?X?B-7^W;9BHWyiQo@al?qeUDwr*V3{m~4&1(IU&8*T-'
    ')@oF6;mWU;`SZ#z4eT_>4A@!Pm?q9mNf3xFG@k(1>KG#D<DEQJrnB2TWC_)xUAj^f*Rn$598%`BZhc+OtWnTI((L(xC81bTX%XUlovL0h-'
    '6bNDxBoK2&m<y=B%0rYi}hEtfXWxCjU+o1+wj3a=MOyg#ljwV?iN6z`d+1ul8&w*avwtvB%PUD&ER^dRC&ODEcIKPdf7h62m<~YfV1&qyssSBZ'
    'v`2!4KJccQRA!C1?By|#)#`)x-'
    'NJh|)MVMd53nyL9;yi?TYHj@y)1aZoGASl7xCFbicjV+T0E*L5?2Pkl=8TuqDXb67uA}DMxsEfK$NZtS^<f(EAe)OkOj7vvwo8MRMMP&|3`w+v'
    'p5SK~6tn_M1jUmSKEzHOjwV|K0>^+;3ID)4Iny}239sYkIFDoJ!-qG}+6-1ADYCTXoMqU_FLCP3vM8S7e87)noWv1y4JRT?W2Xi4Glp5m&uJV-'
    '@X<M(gz0tc935O91m_<<TzXEvOmW)&cHtZXtd`?6n?*bwH*rI5#rN@O3BRC2Fl7%;@sPr%TqGmv&XSi4MmJ9G7fTr4U9y-'
    'sY339o++)z8ku!@!99s(y%oa^;5R8{tItXyxvwQ&)mu6z=x46taTui3Pl`QZP9=G5q`v1xQ0N&rs)9UbP#hLi<``M*)a`y4}%NCTnfYY;b3}EM'
    'r)5Kf;ZD&_(=E(!>cqq<iu0RMU>1eu)Vq<6WmUh(APs6KtS`bLw1<kvph;h^KhM@`k(K(pnmQJS5b%=|ygd*MEPfj*=ervaS&E{|W`>mdnUGcf'
    'm$G%w3aT*cC+e_XKw}fS&P>72QXDvzyk%SA_4dNuU{u^ez`h)ZP#ql{z``Me5w|(dM=;YFQcMSM!9UQfP9iR4wo7a!}|M*BK`yUs_@Bi^S35&x'
    'l&*9v{uKLGWeCHg`=1ER-e-tjl0?<PH=T5uZ?*9Cb>o`UH5Jy48p90v>aa3>Mp1X*reERe3YRUMAwrEsBmT(BtxOtr?5$=uKb{D7b4IfijNSyU'
    '-;Yf4=Q!S4y9>0Z64q96m$EU}Km&ZrJ<-z&e<ICXm;Qi~P0~l_*)o!=<^!K-'
    '&(zjo>KKy<OJ2!aq;q(Y*)pzPp=CT{eeIC$04?Z58AD>+YhkpxzX4SXOg4aBsU4XH5{`*+~o%Wr}d>K2=kMI}zZS3|(u^kLWQirws$T>bcGME0'
    '5-G-}iuFy1`m+TJk5D*POrbH~4Kwc2PMJ56o0l~o|A~5D{d+!CnVR8Yq0#WYa>4^iy^M^SdZ5$aKh-Dgu@TB(|v{fwd6=U)l&{i7T2RSR6hKwf'
    'h=%!fCaM|;C!D~+I41HNH0ChSuz>8x*vMn0bJjVTJZYqJ>3)+52ta*n_GooZbn{hiOX#`c_A1DvqgJqZz9z~!)B_=RBXbyK9%*+&#PV5vRQd=g'
    'n;b;^Whz716cn=n%JefnEj3oo+;_b<qbNb=%ug6D%wKzY11LyPXP#@7PiOchAz<ot5pC@5~m|Q;o2?R|3o*`Bjzq3OAnoq+8(7>5|E+)X9Oy$!'
    'ep3RY{F`0nl3e*U&v-'
    'm2XJqQ2&0#tAVIgvfeu8jTxs{mvZkYYMl9fJLUSQ4;zq&hW9<`3%O2B>wOa#QrBmCd08$rshJ8DM#QHp>+Ac$C1d5k+8alZE)s09#RvWHu`jUV'
    'qW~!vnh%Aa7t%a2=75h*B5xDeO5owP}Hq8RuJDZ_Ypb*YR0!cJLln&8dk;#tlUA_IhyUgNyDV;|jnFd%;<^*KXIg-hVhcJ_W>adMv90T`!h-'
    'c$G|(#e<D*fx`u`mtA6z2q@x-7Eg2yFwN2N-'
    ';Pf|e0&f12N4dmfG<7gEC7b&&B<keuX}CJ={$#j_S;)W!TXaVc$dywKv!WCyHq|}0IBuI(=1#xoNcGqYCAhlx7FJ^>a0|NRy?cx4xr247Vx3L`'
    'GF`J#n;_Dj9jys%ThB`t+93a?ikPl_I0JUQJuzO1K7dp+uc^Xv4wI$@YmzN<8;2m`3#sH4I*T+!hq&4=*;hf4#2K$2~r?y>>ZWLGf!bu0IYg>{'
    'OOXG`~vE@weWq-'
    'b86G<I>;v({l4hpzaI}fwFVHCV;oCoZ||2aO}uV9T_k$DPBF_eKoYRYXzK!UC0z3YIX=LfKtdT&!LJ#xJ+QOhADo;8e?9wfiLF1!H?m9e<uiPF'
    '@$vNJ>=?Gi+w)`GTzgw(s%E?ij!s}Wmqgh*t+w$&z{V}b@6S(;-XgqC-27S2-o<-'
    'B<?k%$ozge#TX1oC{4x0W32Q@<Qi<b_7Yz29{O}$Idhz?mj~~vFD8D{Ay8!xoF3Qt5;gnq-oSX)KoE!m!H|Gb3mnR?2xCcG_`ugDFSan&Dd3b$'
    '(^7h@Onm6k^Rr{|1$k#`lHSA_LSY7nb0T8IkB1lqTbAr1Bwo5R-'
    '$7Sd3AlSp808AH*VHII303b1(06Y4(<KW}@hu6X7yYu6VcfeSPE|jOvnDKq}Nx=Ezm`3vP!ymMEc>2zMe}8;_a(HkWT)aE@c&z8O)3sPHI84iF'
    'm?K|N+InXn9H#le0c3(?j>B0p1tATPncOSpChXc<3z~Y{H9P(bKEFTs6rAuT`?<HZwH3u<phRJ}_p^({q|x7U;J*oc76h&(zBcFs2|~n~QfZ(E'
    'aq8Cct6Br;$e3&6e<<x;vD_Nx?lhcTMPc6=xAGV;N$2IuZoA<*SG8J0SD}Vm%Q+G|_lnyC9%GrO@Ol#8M+wZv0y@II2HJ4t-'
    'i!L7z==he=i!5UFL4vRBlPt1GlrLpiM_z0(<vgfqyY97`sjv@2C@_QC4F#1=cUtxIeTvO4>&~-'
    'O#T*5m+^6)XSrKD%hD!Sr>ZfCFQ_~Keq)hcgPc@rn4O!2_sMKIb3+f;hd(XgQ`iEA%C*KD?k=#ai&t$2q^B5be~I&~2&Tymc2!IPY6-'
    'dlEI~M3Jh*ewSEx95UIMZ(y3Sw$O#Bc-LHZ!jI{|jxd9&-y8*AsyqB&4jfEXlRG9-lcf`0FG@Tu9Ak6r#~j_s&*>HO*($-'
    'PJP+)Zy_SqjhD_8j`<*FG;p(yhQjPFTteu7Dc*Z$g+5F;W3>g(q;+fT2jRKsE9>_V*-oer@f%mH(_(%?A%y8W4Bp*_6(zUz7ZEO|A=W^1xtu-'
    '5dxEFt(!GwHoXk&A9GLZWfOea>ID24AylF>_73osA<6Z?`F6@z%at1yQzmP1JLt^XD{8JSfh7)sx)t(cQf%}*0JCKC$SDjp4}DxV7Mhuc7i9H_'
    'd;r%5Rj7magF)#;A_%vKa0NA43sd9;@ro%*cF9}+Ah>lC1yzNkqh>@tSlD50hxvQLkqcV4KSU5u}jahYzk}xS8Bm$T~-'
    '`?)dC!R`s?zkC!Fx5^u<O^eEi?Qm$Pi~23VMgvB0?YK4BKs6mn4D?mJ((XWs-OpfUP5h!)IlRJgi3v}G2sv0RX|NGa>rNGV%uG|WL1i`<>HuH%'
    'I(=O&4u$PYfuBaQ_4mGXCxqJStiJ6I|q0bP8DV*`8k2ft=?yjC^nbKuuN?vUgCBhN~sO;At+etDN*(iZs&9WuwwDzrHb+?8|f!4b&rf_X9mo?j'
    'eoBqU$#ULd?1+;XmDEj`UMdNrvJg43A>aRgL?*npa$5jH*{2U%KLF}F8D^ei`TPsU&42RRWmMv#Gc`M=(n<1JAeBuhaINNwtV8La8?&@<WkPQ%'
    '!mWdQ4kW&-'
    'Iv2Oz6ssa#YZ3lM!oe5jLMBv;ee0j7Jm!|2n2h8$|BG)&^>eS`dd8OU`Sde!tq{&!ufr<e7ynlQK2F7hYy_y?Z^A&{$R(yrBOqs;eAM4x7X1V4'
    'xMqKc?H1Z?d}D~5tvZV;bgE~NT?ZG8mxAW21?mu=(KH9miD*Kflqpo4P9Z;^E=FCK8Ci#$Pd0GkYG)WtkQ-ODKM1M?y!V%QBaTQi&)Dh$KvUHD'
    'LxfK5VRfKdN*f$}tNq$zCl=H8KnuXRZRSZie>nFZs?c-3zF1?J$T-~PUx+~?g9qY}&+#nY)X4M#VH>;(v!LRDRwj(4*`G8DT8<^h-'
    '5g^ksttwoF)aB+p-fwe1ef4XH-sR4B~r0=P>ht;nCjn?0rM~cSdv50Qck@w7W!o1>Mqej)6Cy;<+WEzZ}vHSMY*l1<k|07w^&d!{8hFgOTOjjY'
    'P>F-fhbkX&kB11Eu19G<c{i2KX;0_j0?-'
    'NFT{(C(kZQa&kmlYB&mjYH3W@7{#Zg*SgL>i430Jf+o258(YrumvK>nwcK?6oEj^K9WBc0B;n*fpW>4C;E}d(p^jP}6f2gh1>`9!2zB8|w1;B&'
    ')1|X2v*2CKphAS^%L1ash<>)~qa0kPEWKOFw-7((km|r1HfV0GWQ92ngOa8c$g36M;^6S>7JJC*?G-Dl6-'
    'ZY+@^%qvF>6YVaq0DCgPyNI&re1JbwHk2Oqrjm=aH3|XK-4Y+T7BR-fGUo16jtb;VV4Uj8?9;7tS@)>GCPm1I^4RT;3%k7w-'
    ')&mdU*ZSdmPivz3v}NGY1@RB3+#{(H+PdgM6Jle1vzE~XF{<%Xr``7Xbi$+Wr}j$CbL{@O=8&-A7@9}mI-$b1-'
    'LL7l8XWv(G4avZ!7Yr@dgsrh7TSv5;Dd{cri5eq-Xc@@)q`uydZQ)gsg*9%<nt2PV-#pzU>`eW5!u>5wT}eDGRcz_7$ux|aTmv_#Y&Rdy{4sg-'
    '$y-a-<luprRtpS(hvS#4`-|Z{+0`gUc;BKz#e#AZ_j)74T@Nksf!z{j8#CiyN&bk8jfI=gD6@XfvgN@DG(>1_U-'
    'WlR6D+(v$jWBnMnEU>}oHB0v?n{0?mFLSu-'
    'IdUFxLwZsxt)gMT|9ZjPp50mK$5#RaJ`<6H@ux1DYisf4tXHt%B8m&K9ijFwl)$boH%J_94^Pf!R5j!@V*tu~MvDR!b{8w7|ug1|*vx-oVkZY$'
    '2S4bo)C>)5JkMbet^$-'
    'u4vs<p`dRWaTa)|CjqsttHVkf;CFi|nOtw15b?q?fn5TPpb4C$chK&e8xNjc(ilyvWkHKox$&lh77&IF&GmC8!^Lt&rhnm~|a=hF<BpVNGob%%'
    'IcvI{l$<D~L)En&mY(_l1I}+|&#HJZO9Eq2Jz8yMgyhz$3yk9;@~v?;8Fww#Sdon-'
    'Ju`@p4L9_X6Y?<}QUE`TXDy=lu8*u-D0lGY_qaDG;-K26U%jcJlqfr<MWkw%v7NI9_R-'
    'EsH7o%iMwt8j&3`5AX22phOC&=8DasLir{gilCeUO`QXI06bQ{lHCa^^YK7mAao-roU;#?IF2R^BLUiIF|kA|eVfsTx%dnHd1Wvv?9PDn-'
    'Dmpx7snOTXBIPLNMMR}r6(YsvrKSkFfoGf1!njPt;+0-!{aguczB0h=h<}4#q_e}LT^q~IhotfyMsv+<FLEV-3GV=`Z#>m+3Cj3XQr-'
    'Ie|%Y1xvr-vJQ}p_?VcW=y@frL<IyJd*>XWXNU&Wy!_~o!rpX-'
    'J^x7s8N}_ufHN!=kr8r8rG#artB6}8AIcwMsE<kI%@}FWtvB&ygc5nbthTe*S#_Kd!-q|7qZf9C7WIG;q-'
    'A?nNVV97W5oAJrT;5%z<;;5GqhMq`vRK$v?`RUGF53je{YBOG_Vxx7NeSAnubaNR+tBc9pV1OEV|_XBU$-uQbzg7a-'
    '3|KQ86bsWW2ee2w$0dar^2?wpX|=%lY$}N-'
    'EGsH+8tWt533R>urwh}JrersR*_9_WB0%VP<G|`eiYB?Sc{UUNqR87rv3dW)M>FOJ~LD=2T~UKIOxWpZO@C^v1EdG<<{b9{1st(%`Q;twy`_V+'
    '|aLtBF?C<kE=c!qi`xvfy<l2Rkbw68aAr1nnIHVgzy6WdWsyXL=)MXWMstlG^sn%D0RAIdD`~WoL6D8YuG5_N1|P0a;`xy8$zVy&6zHw4~(HJ5'
    'nAZ74Td`6=~)pb0{|ObcY-jA60{)&du`WX_5?~yeMBzwp1XxB9~^D5?wm2b|87=R4*dMg&>e_Vg-'
    'j;Yez*6O!jdfd7N03hRy^f}!MUVf8a39a?@;Kyjn@>u%Cc$WF(ZR$57inB4D}_lhb@aGk#mA&dBE_iLe%O#QPfh~j40!-'
    'psAum8|AJa(Y*z|wTjO<oDs>|2ok1MCk@Z(&F@hwLS`m((>*(bc|gZ1bcdnMCOn}K?x#6UB?E=O%!ra@bk?9roZ%$Od4L&XZ3%a3J_>#4mYW9T'
    'j+3Gw;&;5_HVO!D<$ev_g=-!xLX^#r&t1emI#bB{g%2>0V-'
    '7T*`)S?)EG$rwF!T6A7|Z4lV%LZd1M<)q0+?b;Yl^gkCy4||)P;L7Fmwl}r!+^iBqFyqm?%<Ovk#hfTjdFg0C7uFNE~>T6cR!AePM~TygM2s4M'
    '26YM7jvegAEIeJJ-94e5`6P`B;R%2???AzkX9YIz@+D=&9w(VC-'
    'zO6P7~>_e0Lv0O1UWtwk1)TNhJL1G~z$xuCzuMUSS1ucQ<=-A*GMis#7jT}5JaymlXht7$g6fjVx-yNa|Vvg)$3Z3`MkVF~QU@9Y?_pE@NY-yV'
    'xG)lZ%c+{3s9a&ks=M}Tm=veppiMry9Gy#69*L4I{_yiwIuhyj#lVq{E&hIzB&kL;=V#NuQ+LS<7()`Mx`31zR;g?v)B4qCgtc4MRFWn6pPVNE'
    '?L<&Qrd9A2LO-PvoyXyfrXAy-m3J=Z{pzY5q=n`a85du?pW<aBZ202$;9kDPA28F^Q$snWgrIG|#E`gey5ue=%V_-'
    'Y!r0Tg#Yh_LjHIW!@hcK3xViqGg@5-_8GrVw-I-5H8=?<S7tQ8FtSH(OE-TgUIDFtec=$Y%x?;Wk<ByL;89r~6y~li-qG09P+agjq>_1%}#Us0'
    'w(#Gh9L*63tl=^Ky6h>%(qwhdgo*gaP~`_7*ZyNjTMO2TRA(@<M(C9?@4S$%ll5gG5wEJ|w%sJ0UQwF7k)Q1``}8_2B+iaF4t-'
    'Oxbryv>kg7OtZ^~7nmC0K;5>75StI%_@@CQaCV$lZyO=~>V71M8Wa%2$iKf8+_%ddEZ3KHxk{P8;<=)pG(3bN=*l@dlSa!?OmqUaAM$8)Opy*Z'
    'l?veG{Pbe?EWTR+sVNruazqzE$T3wa4Sv*QM)GSwZ(ca$ZVw<%o3G!zy=cBhJPcG6eYlEgcE|U4$fYBV!+iQ6fWc8mq#x#RG@Gnal7#OnERuo='
    '8HoU55luo0Ji#rE(=RQZq(an#h&5%rOVFc{E~WTw&1@|+x7G1}?ied?lus5V;U4*C6yvW77yHm?yhNYGe#ty6`+$eX`gE1Y;mvn#vDwnsdqJb`'
    'B{0*tP;hj%4e@lg+=dN4TarNe3+@|LWrBXiVJi06{q44bp=HRATWe*#D4tdbdIBh|hapovS=K8<WkJt`x=!9J7V#V{KHBy)!bYuymuns9rS3i}'
    'X<HUKA`qPVCW73i9$6*mXnARTSK4$`vr%EpRT3T_O0q-I&zC-K-W`(lS7lx`fR$adx^v_VZ2RbaSrRfOpngT)R`+ig(CKPtHtgZ*-c-'
    '_Kd7%QP_F;-'
    'RgRqS=qI+U^&jv3_6eD0W$Qc<1ME92D`2zuCVVT?FDLEVl>?!KwC~!ubJkccFc3Pf%Z7?8ov^3_RrSq(XH77Ay{M7Ty;<%QI3>*ljm4?(Wb=pI'
    'TJV3Z)x&2x-^ZnM|b%o?4`cN7xqM1(nU%)eBPpGn{i%rQRl(6U%SS-'
    'NW>Q)>tXp}@&E5>yAUo|>~X{l{8U5sl_nK5Y~Dwb0yr{LA1U=}86t&b84G&EY=ix-lkMn7pfy5c<$!i8(`;f9&BhO<%Y8=eKUhgO7quLcrffR`'
    'g{eUuIHS75Vf22d=kWKXW3MbQB8+uEAUQ3c9%KVXYhtzV`0GwNM;j5;%zvIHn?oY(q_1?9plw1FUcoo2`v6l4q(o2J%BO@*tTVbpq6*|4mit8B'
    '$Jg*Iz_W?1NedNuQy1hCTbbJg-!0#=@7$m4TYP-nz@*{jhty+BSL@}eN^9@nb<-'
    'E`Bih_Y>_zV0XH*Az!fYMjP^H`K5xl{DfRI{VGEWAbkGjOq164WZNVgmmXsH>6y^>3SzB&iLbX$8)6BLQ27&QYQqnBr1H?0`#|(=UNb%4l}a)i'
    'gisooCT2*!_WXg8cX$I#e-'
    '(mX<V6uQ`qL@M$>CI(Y0=wO8czP3Mn;6*`fTiQu>gpN3^cAIvpV}xSyNXoq;}(!^W@jSsyx~53}aLny}TGNbgAxDL9-'
    '@rcU9WGz!>?KtHC$F4Qmve-'
    '?RoYp7ASiW1yIAJ^6utJrvPsC7l1r>YM=NvR!sq%h!cMVBBQEZxC?r|yu8G=@rU7uThQ9tzMt@#dZrBiRgvZmKiCcRrkxdP*&x(o-'
    '=Xk3Cqm9e)B`=Y1M<hQpnK;oofNEbgVwg2p|<L4O)_`#e`ewM7xURukMK?~EH1*9+%>u=o)DB-)$3Hei743*nHAE-'
    's@)wmX7tSHPx!)r~0If`<#n2R6W+97xxGywT-OywBP#{+KkL@R|;UEXS9yr14&8`@(!QN$@r}D&@r@WVv!ynEP}zCPEA%_4H^t!viX=KO{c7S0'
    'aMM!xSUDBFkYRUBE`4Jv1TuwP`$F)L;lWfAfZv^$}So*;2ZYjfz3i><k;kEAfSmw&29cz$UC)pBqhCv9UWJBtyEX0e|H!55c-'
    'xf^4!Qrx!tyK|*4`K&o|vQ8W%hzyQ5KZ8k;<9gX~K#D`HnqzsFj*05U~9=$Op99{Glw4rfD^j<E_Gq+Zn9o)Y_#9M98ocuu_=8Cs1;o}OtQ-'
    'O2-'
    'RFWYx8?Z;QwsM4oPNBJ``)uFZp|X<f)8NnH4pnUa+1Q@L6PtL%gklVWK$~WQaZCbX;Z9&8!}ogb&Jj;LzwP&$zwNg@bN0};&m$3s2^meDu#!4>'
    '5ly?(^vt0{3ze=i=>2JVe)1Iec-o_$WmTE?Uipt*aNAmSD&X1%rz`C$d^UhEBkwT>L_O53wY2<J7|sPeE(SxE<jANpfIZMOpWDNoPGc8cXPCn6'
    'xBV()(eYaQZCRwZwn)#~1O`*Q=E`7S+n@n#6IySOA=_Xa(X)?Bz(z3MuU<0j<4?&&nmdc4ThK~Zp2^Q}jQ!1r+N>+BZ%e=W2BtX!3P-'
    'z8zKIPrcHtLoew&L_1+h@m?EojYZ0N%FQ4!v9s2pSCkW2q6)(e%(IOY<9pFWTd&cfgr)+bewYJes$r*Mww(n!zJSF7_g^>Uw}8^#TIw`y7_-'
    'yQ86$|SFdeCqR{Ci+YRDS$^9*UtN25yrQgR<qpOtfFa}D7%7uQ5eg;M-'
    '|j=5qVACL88Sk0e(hr((2dM=81g!OT)Aolw8nM=hnI284Lu19hS`tz=ZtZ_cn6}uv*%%V6TtOA$&5-'
    '+l#J=TYJL3jgIo3w4r(e^?1l##evp9vp1vDYvLVjjuk_9Vm%rD0?T6vD$kLQ)!|etb%i;m#jb16d%k5_u&a!)=i_G6p)7!N;}A3@vp%!tKqQ%+'
    'JCDhg5cS09vWaS9@)F=)=`D?W1v^Hh0da<i3za{};8p@%mM@?e*)ktdpbwG)auNRtCV*oxz=S$?7{=ii-eC`0a>A-'
    'z24JCK#x;vb*Zz=2lr{?eMSKuu7V+LHwn@(6z(J;KFI6c-Y%8%(kijb7W?bhxK&ZQPnGx%k4X!uwL*H~Ts0PWm%HoGA6!GmbCj>-'
    '3CQ|3y9*q~+9rQ<-'
    'zM#(HPwi?v_SbV53_u_Pww5Q;Yy|HHNP0|Uu%X{83Ngk{P<n`68PhKz&X}mUKvXFxSsWqr?FkEgldhaOESaKKGUSjneBOkS{lCu?x1yJLifxV;'
    '4;Yf*4oa2{b@YL^68*bUfCzwTwtsZ8?|o~kS0KuJR&c6G*@2=WwcVtHY@HEa1iB7`9?DUeM@d2GzyLMQ@ZKb^1WY}y&^((jg@6SAyPG7V346m5'
    't4g6Ou&DM&x<l~==V)8ch^cYCE7n{HQWZ_3jM5c_>@e@%d%R}~|E@5drz2fdx~<46OeeRuyH?fBPGb>!j76vreqM51i!6f(E$aY?dTj?6$sZ8)'
    'AF3sfP30-#;Q+~ctq;U5xZO7nt#L<%<U`ccse@eW4~8DUmV1I;=_<^C>W`#$E$^*{C(5nBHZ-zGBJ(7=hE7^xHr6#}6s`!qVe-'
    '1rs3?oEK<x26)}&xx`YMEn@y+J3`t-'
    ';8toR6;d>nD@w4aT~MZBnauy*q2BOd=y^6>Ige_eo(r`5(FBI4&NlRva{(SXz$y1LcXuV%_k<?<(gGZ(FxXd-eR4Mm)WPv~ACaIS%Dcr!oTR{9'
    '&PD}Hw?j`P|Qz=pMb$&ft>CUTRvCOc`kd;ilszn^X&v9Q#Lhag2%Qs_&$ip#ua`VwBd1A9ZR*`DgZHHYA_v++oM!A&o+MK~3R?(WvS7WiZz3!L'
    '<wPwO2m6!c%Ky)16Y&0?2&VmeyDl(9y=<ZJPXeJyTnUyIv@0I?(MmHjQCE85LM`YAK()my{IeZR{B?v?y$-'
    'U?jwX^slNY%(Ceu#LLP@nF*eReB`cuJuTGE+*G<N)RjYsnR0>R$;wQ0ve3ll|BjovO_`{q;^R7Z}CRxJ>rc(-'
    'TB}5MtHH#``|y~e6VpFt~Epho)lh7<T=C&ZD$Mw235FYlxNWrPaQR502salG!3Mq7QO@jzUzQtt?xYXu>EH(^f)iXWP{k8TnU#1F)NEqwNlfpe'
    '=H3czCw3DI&YVFv2hUtyL|=6YPpC(a!NBXKIwgo_q20BxBG3<9O%ned3Gft3NrsK3i?FZeIH{SutXw#Qc*_s#oqX2*gnzX*lVnqM3vrDU%3)Z@'
    'CLVx$OwBNK7(BOs<h+ROrnfHS{^59P;8|Svo8iWod!B=aIN3-'
    'OiMbhzHL4y3~sPj>ulx9PL4+Nr`yWO#x6z>kb6_WW9V<1rK*{gmY&TVEb;eB$5{R>uabW&nY0&OWzyy!p0nr*<2D&1Hkq|+wb}_q<Uw7L(5})L'
    'SslA8IZKojx3$@Mn@mB}1Sz<r4oTgek-'
    'A0Ir)v71UL~w{vU;dCC{@*JCR8>wHY<|23acDv;R5iQvaSltAD(IqQ7pAeCG||%zHb{_yo!FJ%(X#XBcO!u1<$g$_rKnt(g~f%c}!S#a5J=nbE'
    '-&2)f%VuA^|KuGy<Z4mkVS}T)8%>^Svfo6*|!D8QkeMcIC%T)B3Ezlz7fxjoDgsl{wd%F=5+XH3lPM@~Y0E`{`E=tTAw>0`1`+G_sqKU(9d%m~'
    'BbhLy?Uac!*IXaq%Co!0Y*96R}Fy7i+<qBr4QI(vgnWF{Koa_BJL#M|g2FsDb=6l+%qx^xMV`HLqW=ZS!8-lXMvho9~-'
    'tb(K+;R9hB(o833O*}W%Y1<vTQ4>I|3!5DNC$~1p@)<cD@DmwV5?zXf>15WValUANpcSqY!h2jqCcu==OMF(G`zdRH`-'
    'J4jWX$H6_m~{gnKXeG)cO2YE+n?33aym^BVTy6j`|j>x_k{@N4jTf4yR#1ihL#t)A%&eLGb`Q=f$-Kwf1J!(DGc`qe-A;zlMqt-Af>t@g4C0|c'
    'Lrx37axjVD<>VvUClyZ=COs+ZMxaW(23%LCMg!Fr_sV&G+(7r-'
    'J8t3)u=Td0<4fkS62lK%4NadQYShqp4f6J5YE5fa=M(!dja@*+ntSeI)84@ps;Dz#tmu~gWnu&XEyT6Wk=b>9t~m{Xs5BVRmlTxGHX;_S;t*V2'
    '+<PKpl#FUu8?KXUDM=Bjmq||mdjP-RN-'
    'M!7#Rk+U3AeF?R8o<zNIPgu(WxFR0Nc9SFerAu#Y1<RvQ#F)b(~ews(8xH{GCLal8Sng5UK=M))i=BzgNlFAP71J=t8>40W}k<ZE>`t{nW<69G'
    'e)X@Yj+njIj7uv+PcqUm6@?p~lm7_Swlg2(;QD_06XblQ|HK=Hlep4Dsno)zH;oUs)w!D6?J!~i8|j}7{s&;?W=V=QIvE?xMQ+By`_2IjoGO~v'
    'I0Rv1!mM48na!wcazYV=E#^>p=(9TdeI>lLuv`6_U-r^40671-'
    'r3t}ZN#{OJ5aG=j3wIK=~qyfcUFSRk~aID{r&(HEjWikrk(NEk5$2o4=jIq(Q)Y-L97G}RVnYl@W7{vW%9rtMi`R-`^Qyp5-'
    '>oQyY6U=gR%AxT`E)bc}vhW)}p@F3Dr6gH6cFqOib=cFZeWbV(~`mk=(VQmbI4h)UW<f{$ygerGATI#slt6x=271PVeC}mzLCWj=du)Eu9OD}F'
    '_@71TD#FyD9_h%#3u)LBtE8uledaaOiL2f4l-'
    '5h_qCx=k~^}uXyxJ@;r0#6*mDKwhPciW26Te0^W1N`dshda<4vn<o*>ax;PRrs4_!ev=pAm`Lq`m%H(!;mAQ%Cki_%0!gCkG_f~Ub@f<7;s016'
    '_+<MJM9XscW!FEN0ViW7m15$GJ?b6q330|^Q_%&lV{~!jsgJ3q*2O1^~u9>!mzMWeNOEIX#ynHHgu1qrz%|*q#LYL@`0hQ*}AFwE1y>rIt<$(z'
    'XGH<<=^uwI0HHVUR(=I#gBNAlfIPnT=5v7+0D~&n)|jSGr#h%uv+W<svOn@2G*33Qbfc;nB&Fu_Nr&~e2#M7UK{;y1%pwFUZN&z$H#wdZRRwat'
    'BafftGT#tKz}U$%beaF7@@eTNma{wZNakWHl<yn)!XI)S+_uqi<?R@1gwoORm`{xfYX6J3sOT-'
    'xIxuzMW}#Yg?`7r%4B`rc&`an+lfd7W(4Y2Za1Y%P8Q&*(0j?km+4YmwTC^$BzELoT@SFwB#Zo-yhmE|{tQP1se*6<A2z)TM>oDPAyusUoNsV`'
    'MfDeUw$?YY0eH3XBAb%6x6}1%*Ywbhn?KWylxYDEy>Bvbh`5qui}(6a!Z=&^4Z87e>T~gRv81#-'
    'oMK79dG#!AK6~tv6@^_9YFmt|4X|baD7=opz0f`SDu3A*qu2+uMhCjqf9<VaWuh*x%8cJU({;3b`^Oki#r+@r3Nn0SlO7YxjF;&KRi=Dzf=LC@'
    '3y^B-'
    '8$O6by^^L?e&Z!+ly!`xUSe^9o$20*n<Twp(UIn7^|GTycZ|{T;q3J9hJPESnR3WY^#z`iSa=sPwV|wG?0W}QIW95NBn&u>F4Ff7Mwx!$sMgTj'
    '+wHZ@TQPtYo0KuqqUucI3Ux)BBM%F=IZk=?c}am<fU#2-'
    'w^=J{`^vprRV0YHs8%Pu>r_?ftXDp~vt$VotNLBX3SnItEBc)sDjJn!?_NGpQNbJl&$()syb#gp3!@`b0hn=azh-'
    'vVh!L!9FeAX=&?igYg;A_^S@&|lCq7;b_d@Y&?-8pFN14TbVE}Rp_X3m_SFUiPj6?aOB3N{GWZxAMY|!s2Z5rmOqwRKq-UKwMh_zkL_9z`U*|n'
    '2qs=+(M2(#|LTM0Kj8ekCDq2PE(7XTc8CZhpUHBV^lx_@eQN@Le3V6sUZVM-'
    'j&Lfv^a<P#OvFk==D751q2#(PLHzRH%@69J1HS1ECfh>AsvZUh#fOldl>j=1Dew48%$AS1}Q8X*sa;{{5#P)_7}BP4K#(HiGrp>n&*rNV0@Dx>'
    'FHaoEU@gf>bCF9!K5clfBwgWB6pZRpv1Y~*qND=D%jQwhj2=lCl&6m7gT8W-'
    '(ccCnp~&{>a!x24q*)rva)yUwn`VVSV1f`_qk5|^%A)9m@$n%t-_+J59d2sPt#V~-'
    'Ri8UNktjS^Gc@J{L))(P_ON@@m6LVw>i6`b#WUD0H+I?>XQVd{}pt>OD_QHEq|CZ7yxtzr>6>p?ROrKaSBy1sFmsSPNH3QJvdluelQ`Kr=xgf8'
    'D>N9z>zwGyT6!{CMu`;wTg@nfX2t>Eh*bSOANKUM`tIUP!5gl?{ijO9|?cGsj~^6Wte27+N4{%XHuW00X16s&Psm}!%ya2vQ`CC|jdA%ie%a21'
    '0P7W1Z6Wdtx8GcC@W3irvNY0PlTEXsxAG&F+ZRE`o0Nf+f#t8E@aslDYn)T(a%9%oJCY{ogs6n#L<0c_t{^9gI8&3rDma>%Hjv7@<|M|C!wHZE'
    'pptaWMF-'
    '`my<u4cJnYE4aB*p#X%g8T~;=`NWJAEC`%nIDzx%i1+uQCpgSeF0W1gk~%(bp1sC1C>>Ft)m60^6;FMIsdnvKz0UrcS5M1Q{x1Y`UB60B{`Wj@'
    'p750-C3#5Ul{?HVRXe#31n8;THoA2tHrTgaP?sHjmod~O%S>`3RHLuzSFP!D#*-A)ywW9wM`;r*S-'
    ')ohFV|XDzA2^Un#VOx3%S4AoL|5(7x%1L555b+XH}@`$I}Cc)eKWWD4iL%*Wa~$gh{^I{y)$au)-rV5(ON^Zf>Cp-A-'
    'T?zJ1RFWp|l&KnOM%$B1GafztP@}vjEDf5gni5ncIC<;Q+np<l&F~?IA(^=I#;`lKy9vtRzh><u{dfm0vi&=IPQ$F&V$6mvJ4R83w!2(46nm38'
    '3#xU_x=lSu)#UtQS(HGn=vMYPt&9L(8!Uur#4M7$%866A_D-'
    '|sqX@HN&%fh5Bai+;)LN11q#uf|C?qy_Tl}8>wLgl1b6z&Rs!K7Np^i4|q=ka*S{AA{!n*J`wBztCZ_`dTMVM;MSrQ6&{Z&B!_PSb=0AYMOfcv'
    'fy!@-'
    ';Au;1V!Jwu+gk)U~sgH84q7l;qVzS(_h>lW;@N30hr1tIIL4>Zx{i{D(t%Y5Ouosfw_(hlyaNM_Z2sZA@#6#wL{`dR6lz;2s&*Oi&g4qO{RpNI'
    '5~oHN~7gdG;sMRFN#FI-!KlNZ?nezDtGf2xQ|<Inswr6)*1>p#L)Q5dI@Eam}&4;X8C{ZrIz&^!ampd<mwpI)+6TME0&<bw_cfb9h^^GyvIOF-'
    '8E!uu8UA=Dz)}HMBv7ivV_YK{o}~W-OM;iuHws8r_*)#1xbcYQD8*2e2Ev5A}9rzT-~YsH_IVc&)FJsp&5wB7EOSucoTwn9{(?6-'
    'PJ38=m+ia#;uk*t#4YT9<_~ULW=Z%3yt11Y|M$Fn>CTjZ$VwLbBI0YX^Xbioi(G3vF{oh?<-'
    'V7H@@{p{hF1iiOB6jk74G`t{$nX<6}?Vp$Xuqk-sNG9g9fFJVMZLW4xKWAxTw7D}ah--'
    'MAQrf93BG>alA1?DJWKkQ;2j?g@kHalcUNxkkf>Dz#+3)3T3Y+K*FQHarr8Wb;;lqOo6kK^#Gl!G2;kuuJJ6-RkOl?Iip%djeufn-WWwN*}PxI'
    'vk;>GDn$K;Ta#le@1pQ5KWCj_XA1+c87A2(3qyf!Kj#$zw{1CofWFh>v^Fee25Fq)O?x#-'
    'Vv)C83>ID!#{JpeuGx==#irJC?t9Y(%rQvNWxv?p!<9Vu}^b+3bQlG1sqIy++mHtTeM|Gm5G?2DXWr9DXx07cb)3oYHMx#+Xh%%pZ;t6dJSq0X'
    'O3~x%X?Ww;k5xj`KMFf=IFE0jVd>hLTe*W^=>l7!lh?j&SNFXM}G>%h?<b&m!8j)69FQc0@akbZ#Lo>>2|DiJFuobETe9xB%p|pr}4nkJV+$yV'
    'CdfIQ5rN;IeBK=#{^}wZC`Trk6|+-o{@7+3lG6R%31~AoWKw3alUvn0wV;Pn%TP-ozyzQ!||0R_V?a(>H&Ui|X3ynkZV$Z>Vovx<&*#7#PQ;l+'
    'esGl4W@+shFKojH6VKid&jLgOUbpt|(gY4IP*OpvZ=*k+Yeziw|+bgr-'
    'a}m=`Y0lQ6|2KxchD&|(7Ufy2pC%3IpX0i|XQ0)xNDJzV;hs)z!tRZNpH^8c&s&1_J9HN-qxF~$}OmWxrXkD(Y4p|#TN&cz>JvNUeNCuFlTuIy'
    'H#hZ>0j)F-'
    '~ITRLdsJEt(O^+hW4)q_<DyTt3Hp8e*#*&P$MVz`hIx7*<h5yVHU6wyJJ2O>+f<Z#x{hRq|w^jj}r@=<eOSPA#q#4g!aG^)U_vSkHvWHq6+v)*'
    '?AD%<<bx6i5}Gs0bAOIZ*JSoYY&o0ilQ0#L2Wydy37I$LG9aO8402WLmxs98z>YWXBn4V2PTKPhEnCD6B>icpq1B;~&v?$U0dq~=lcNgHk>!(7'
    '(f&^~+odc0lhyRS*Ff_TD}ce}#BbpPE3F~+MwARktrW3etGp&4!oS|Un9W@QNx-s_aw449RsPH!eNp32w{)f1?rzaZnpPAFgCEHdQ?RQQ)o_(3'
    'Wl1C)PQZwoy}CqFY{;R{2#ZmZI3kD!GOa?nQkXWfS7sprc4yLuJ08i(+yaL_1ecrY~W!(sw$D$+EE^MK@~Wq(*hYbd*ft_*BKAfJK&xPeh}18n'
    'Cs4s)Z4;)Y&WMJtCeN=)GNXv1gLP!|!bqEY7C3ONSSi{x6+zoGwiPIOxm!Z|zL&B-'
    'A!YM~DcDYYmtA*#5DDQFmQ=RR|Oz!_uMU~Z*_8SQIEp%$s@IGsIZyGKsAaAkSoMbd@e^#C&hO$tI7ZX$RScsI&0{<U9QF2>F0hUnr}wJpZhFxw'
    'Qv1D1TJ_K&n?fTWge`OMZ#uF*(hAtQAkMpl5$17i3B%{TI!P)7YDWsMF-hJM>|cAQ=l4$+R&fyZvYMitg6>4-'
    '6LF5VsBpgg^f79%rUSNjaJ^5)C5@9>Ux+TGyzZwIHpA6y=r`X$sZ-M05&-`m=-'
    't*sv&U;O7B11&uLaQN5bBY_6akKY`hAD<l_t1@Q!(ti%BF<+mYLd)j|rw$@{=lIjd<MR{Lt*)yD@Qz_WKM;{~!mI3-'
    '^EDWK0c3Oo7%SoEH%bJxvPM(vDS)NuI$qFfIVY685hgOZLW?cl;l06&@X+EFP{tXZhFm0yNaTgxWJb=k$e7CC#X})~-'
    'ofdH7K*K{cQ84Q@2umY1#`Id0cg+3*}-X`rZeE>hPw53H+tUb{?d+m?a}y`Zg(#pcYodspM|~sU-qAk!f^ELm*`oiv)}3N?_E9HAI1Bfad*_|_'
    '4eYuUU#p)b^QMI@zK%oQ6>0pdmN41@ZTu@CA!*s{`{A{_$um*pLh1IMiD@Xp6~xMY6IA-'
    '{pji{im$@`{ryfmZimmiz2{MV>+s@l!Nu{%gY$#S59bK-'
    'MO|L`3YQ?>1@Y`Ejv_KD2{uY9$%RW+#S8(fOXpUd(>fge=XGJ8z*dZH`T7{9@3D>fkF?HS6s5{f*wb}KD*i)K(~t^|W3c4_&w91dYFR%PQ-Lac'
    '0pben0wA3U1=1KF>(X2)ed&Brx<v`H-'
    'OzJ7=uasgujo;D!iwNeKKjv3kQ@lqr+~F+PGeWhXrncW@1x`zaEhzUu>!~sFg@!w&t?bBIt);EpSUexXT-tmJ72khZ*|q8t5{oXwbgFZZM-'
    'U8mcMt(8Jn#vU0CKh0<dn>;#;>KzOQ>uU8dv4-'
    'xpo{_v2xw{z&M6x{8p?sD+RTuckFvN+ev!;nvj^$hmtj8n}lAGBghNp0n0P@Sd(GV&6L(^n~}8p77pz>9AVyo?T3wm%g(p26<gM2QoYlW09xm@'
    'r6bvalt}MNOjAee(&tccH~H909JRR!!L@V&td2=6EY6-'
    'a>i3p3dIaB*9K!=&NNWZp|H$#44Y8L)MYB(uMF@Dkc21Ka#j(Qxgx+a5M~vqQ?{c6HN#*j_$}(c9rCD$R@-'
    '<4)#y1;t2>8PwFfOm7pXqUb|M1NRo8X@G{zs9qq2JH3J0e7p#LWi>rdyE)0RVPz(Cwc#x+*GyNhsDV8e>OSs(>O!xx6vg;vaI;vldl{<j**7Ng'
    'UOh`SslT(mH;cRPNr3Z^gg;&e=v<LkuO!1&C;$L*(APOG<Rb4!J|4rYL;;ph$dSuu>d^tZ&<Apeu*7;thnb~;Vv2KkmkgeIx*xuol3>LvsBh!Y'
    'J9P%7Go5aU|TfkWp=eHg{lsdIR6hUufPV!DB*Lx)~HI42+f5aB_hG0dT{9<&(kR?pdXCb%UhMt(3n3*u1G9_C4EA`mRfN!Oq<?AewPN7Jl=?KK'
    '^@(}I6_CD+yD(NjD!2BR+JvjPC<zVJ@hnSqrZ33tLa)XT1x#X_+ArR(6ry;KIwj#HK6F^Y2v7L03=Bj-js9WyYi@MJE8r}+_kKkQ-'
    '@0CE}V1GdWxc7vUU@Z-'
    'bb;qM<$fEDP7@a8UG9i`+u<PAZ_<U%+DpHsh`g48+5E%1ibU}dm$RM;V?SAM(IAwMNKM>_WeUo&*hGQ4s~QFPcVm#)4q3l364l7``HFK36CiNf'
    '|_Uwinf?!s4{z^7TJ6vdf5k>W@n2()S%=Tn^x?T2odtt7(`2?A<f|3f?=oI9tP2gFKYSq>)-XjDG}9oW%%6nO*c-j0##0Sjds9i0l-'
    'S$+L<wL1i3mq3XbdF4Bg#bRH{8!oOhV%<^<s%fUiC!({rhub~-'
    'CYCV=vJekk7Q{7A;EV&Xmrk!`EZ8iGqA3oGk&HV@cBYwzPOT#yL}b8ao86Yt{6vy)*hi|!jw&L(Xxg|>sCB3SKam7(=D`k$^^%8QCx#VAz)1Jr'
    'ZnXfM&8zUv*edfWK?qV~hN|T?Sc-'
    '@o#WK(#|HZ9)xnX|`r}Ifjr~Ws$)1;>cN(QQr^LtNRR459*IBML1kzFa+hn_nG632Y<P@s~p$!Hwr^QQ)SwP5`hDDgfxM;{!dAb=a$dj<U=+4m'
    'K%6F9HqhYZsXq!K9Jb|%tSVDK8EX+ZKieBY8;e~CCLo4P}{)PPf?OvDT$=P*|V<0PyZ#gy)l!o8<}Y_dD+=n7z$nC&nekK>VyvaJ=xmc%~FvK+'
    '7__RbTLKi*!JP+Mibg!Oo>;zG^i_I3lOZO-GP*bEbeX_iBq7f7cdNC)pWDcFjOBYLyhXXR!163$Q6b)az5&7ZOA+2Ss1;?a<IfK)z}_#VhyLH8'
    'C_<3Hq5K7&IuNqm#34;!BO*l9IG1EDmh*~>CA@dXCiHX`CpGoMjNo7`5Q6ygxC`wS{KOjP1evz?ysjn}gQZ(mN5m;R$TV_g4D4pg21o{&Cv;p;'
    'T}hHZSEB;V>4TsCxC+y$8=is_YTf+=nQOB!H=VBCfHcLhuE&Zhmo!pdMUD{&j`3M~a!38q;=Z)P~=xLi844YC(LHqg3`7j9kl0$<m?Ix;p|q^7'
    'byzwDPU-ae5#vpBO7VE*>+g4P;K4O#B23fNCY*f>XnIu}xv>cT~-;)ML3-lW-GsuqW9B7edh-'
    'B<j>CxSNs;XhOMLBWTumL0_Nl$@u`+<H!_M;s_qZI;(+<wZZ5WCded;SrJt{(s3vyQUFDP*V><QQlytcZr7vbbyCMn*Q+Ve5#p6&K*Qd2dFi({'
    '&3W=@7sSgqsFewKS{#XJP+~tSV`82ns7FnqO4I%Rnj@JLJ@>RrgW02Oj^z#Xb7|MBGMNblfY9~&uBKBi-XJG&krt-9T!N>1gOJe0u-*eOE4N-'
    'HXgGjLvZbCDg?11g0v+f77?>Rk<qzv!9_d&1#DcC5#?x#4mO3LL+Br)lp;DTh&-fY#dP63tnfSV9T=U~-'
    'p1RS^>d=H<hsg)pJLrzQDjLML(Bd&te5y#PBLU~Fq}bb828zx<_>08$@LP|B}IZs5W_Ua2LYJreuU9KP%zerw5XRDZue;?R3DU5e;XxJ7%C&zk'
    'BBrKr5aB`Ke~BwI{8mSI)>qV!x}Q*+mw7Ss%`idV5OK1T<ne`W$oyxl6Hi0HZ-zP%GQzau+eP>g3``rR#~GH=GOS&p!fVVoYyx9@Py$QttrZ8;'
    '5K|F+!o(2@~|wo|6brGjbd~sM6EA^-'
    'sLV!PPl3Ihi;3CG$(OnaKz+B>D;z^PVq3~+eJ>d{S#_f$FNz28#inRGTC6plT=%OghV|<UlU9N=NwGMNh(-'
    'bi*mHebRqXl1)a9fHb$#d<QMxNAkPW3cNC554HTT~G&X~D$?c@;(X`b`VMjk%VW+<{ZDGBX=d{{AODtq~Fl_rwuR$Z|hfomWO)*k!%#l1ryEuS'
    ')V};1BYV=IP#^FYIyUIBsaHSy!XocWkdDZZlFu=&G>QzogKw4gJ%|zimHA<lJwV-'
    'H2J^_}TaOjnoa;0|+^3_#XU4h?Ix?c_}KrJ*^bdKN4(@BGq%ilc7h<TcCdYUxAhftDQ0&TE4eBXz#qib_~BHNl|VZ?pbbsSd}UnlO?An!x4PQ3'
    'sX<d5)F#?A|-4I6cr>4<L=l)yXx&Ia=DYd~Y@)9rIW&7H@uP1X-'
    'ITFW)Hw~%xnLrO1GmX}FkjB05cb)S0YTdPdz66C@Fc&G7#EPF<FTYWPch2a%NJe3)A+Wqdc_Ru#k7<5`*7pPKK<{i*UDEtjG3ka;!w&cjC5@;b'
    '53(w{ZU65PEh5!&Bde>4O%arrUr=W(M6vIcM(5x;*ea^weL>xG=Zs(Vw<D-'
    'tNQBjyuH;J;ZoV~pbMX4+*=`j8r{RS4VBZGLq(($}ss<2BH0Jdf4OO0@^yL-'
    '=vuUh+J(9pF`2cMaXokoEb;MhXk9<IQkGc2`h2J6B4O_5OKRjb|c9KnI|b__?O1c^CWJU9WAw4W4pVeU9UuZaiAaVv_7cdW=}N`YFKjYSMr%$G'
    'SD)TXF37fv1LA71}{ajD`<kdK~DfJC8Nm?0$+qVm5oOb!lvl`rRb_X2Yyp-L$c1f08N?fr)FVbFyQ--Qjo*KS#_@eqilR$}I!vVXZYtfWgP=2^'
    '#H(5Hj2#AFGsEBD8A?B(M%hfmbkhcEZ?{L!+jV!5$T0lSI)l8>8tP8-'
    'GEs5ws<%owlMn4aY>EpPepc0T6aPNmiRd>er4Q}Cm69#a%6SnIyQ3!WdGy*=)>dHLm?8|kbQ6XQt4RysMh)KNM0@Za-'
    '|XsacoSpyuXfd4{;DyG=`YH)&m!T)&{L(vCl-'
    '&W=m^_BshCYO6fP3g%feLv?;$VoXdcx+~`?~?S|Gp;WaBEpw)|31v15&H98LwO`SlKtN*!`8=rRl$7qK?eRNvm2nc8afwjUK6>Q15ea=WDO;$s'
    '-AQ)A+qtxiRal;&22anT(U_kg|RppnvqnOTHEGgIx^`;B~v%0#H@7ww0~jCCm4K_wCN!#BS<9yjKMU6k>`Xy3jyu7cB{Ah+x~v5hw4PcsbuYBn'
    'L*^PRH#|sdcRK!72k+FT-GxQFJzGwl!-QnC8jo^W%p${x=i9WUf7>G5?{F@a}(=p3QG8FUswJPlq%t_BGT^wVh;mB{riw4-'
    'REBQBrH6ag+KUOM;Bc<j*RenfLoq`Z^}N@wqVg`;o+NANHz3ZyZs+(MX~(eifGVpK`Y<%-'
    'BuheInv>%HRlZM?Fz1v3(30n@+COI+5jWoc*$2gD@qWhIc3i56uGj$xaa(I{?ZDKX;(3gE~h)^r6inUMM*ld_lZ|t?2<8e<mICZluUI>qcl6Ev'
    'CDL{osT$jN@Y<f07vc>-'
    'vZ1>bcSA`>r$PaT8M~Bd!TbAO@^%G+bRtZaL0EIQAGAxYc;Xfv%pA^FDOCL`WmV&U1iNSFv9mNuPEcLE5fW$6AeuK)$;6jW<pe;|33>>qr^`*?'
    '}1qbh6Ce}I9JKy4n@2~rdhGDlh`^IVezg+gj??lXY)%k*I~&vZuo+n8Fbl70;p=h8EvR&a+gV}6kB~KikUg59HhkBD?=~Ys_BL-'
    '&>7_jC~Ve@o06LnJN<&*4fc^^uCg0$)Cf~uuhs5aXq57VunM+`M!}c*IJ1Mhvg~Q%Dc6dE+Y#k#j!{D?RQb%{rWkcpipNFY`FL<~QD5UkUpG0e'
    ')7^7roMEaeBqYol1{|kkN_ihF9v%VxUK%EpYE<fDw2GAaNnv5CfC*P?8K5s9r&Nx>PtT;ZQ#uZDD1UU`D?cfom!=A;DUz>p)8PnKmmTX>q)hT`'
    '=}4zI0q?JIJTEv+_ACQb()meD3{S*3A!&?sy$Fl~I11AbYSFIZX?Euz<5K0cWT+o2bC|Px4jYH;ntBQzt9VBaKV=V}mCPsZ_4dRLKj7T0VUSBv'
    '=<F_dGI6nyB1L9l3g&o?3tL0ilRUfo4nIoej)WeY8~m4^<c?I19fn*iJ0$f>{!atpsT=0kh;%3G!!<M-'
    'L+BmuUG8tV>N;h`aG!^%;lvc81C!H)YJdds1`S$F6vHI^<$NPbFZz4;MRl0T0Y019Q+tA2rPN!i>_yiu1<%&^m8`H(9DkchUO!{^Zu%u3X@Yr!'
    'S!Wu%oi<9uGBK3iTY&7^9blw>Bj)V4P8<K-=YQ$V{(fCt%@Ve$uiM)^CH4-j+v#tilhTvx^MK$EoA?8o8I~@-'
    ')yLu5dRUz6b)eoi%iOi5BaifCUqXaImV2_XD=-'
    'nFVo!HP1b?faLSZ&{)z9H4brC~~y*{`&Ig~d*FVL1*?wv=M2P#&%v2}iO`0kOqR(}O3eGP$bAyk6i`jKo`9JqA^bS8-'
    'iu}1M|N`51+kKcSaKX&le3_2{_wts=&#d5kRTF#r~o-ZgsJpiQdjB0d_sr&%(<k_@f9b3G@_K5E-'
    'GRuv#We%Xy_|ELjvS1b7$<guIC5A6`I?tL$1PEwmmxbsig^QJ;uU`NtGPkkUn(5o8q+r`AL)@!?!6~mE>7`!)Fv-'
    '+t%f|89(Z>%bXO|c3eWwa@HUt?X()6ZaoBrX!+0n_-!R0Y6=$0iRz3tG&QdqK^B#qz&;I3GTQ>ql+%N5fc93H*tF=M=^Yh}|&R{GI-'
    '{rAh`=HZ9;9}g~1UY{N-K66)HS}S4-YE>|2W~@-lZkHz-<~g9X47A`V+T{Z9%-'
    '5CS4HcBCo~KEE_0a+jp0)F3eY#go5?%+&vB9rTQ8DYvzYMtB(Xy!b+pY4nt?7OMVreIU!@d8X9>`juRY0i{T|56P<L}}4d;b^4|G%>SwEX`EM*'
    'qLE_+1$M^Zx^b@BT*zuee_zC>U*Tluehjv~UeKN<fXulLdn(NE^Td%FQAJr^pE}gjUo4#0o<s^o`U6V09z38hL?{S^X3y>b!2nOr!ELM3#$1y?'
    'Qnt13reb=&xKiGkuHVFnC=YS63FL_V9&NcMWJlhnAZMzvl@YR=aUMp>M+1LO5H{B|jK;ciZjkptaO&9JuKum3I7!cC|wU))eiM%L~JOsxOks6o'
    '@M?NkOsuZM(K;L0vP`5eZ=%QM{ExM1OQp5;FD+3JjFxB3B`agjmS3m<!wF83;tE{;KvFmzxSWSDes3aqJkle>Pt{VD*)1I+3e&EWVXR!^*ApO)'
    'SqMk7scpJqzs~cU5OGmPNx33CIbOQe)4q$cl7daYbBIc6`OESKa6HEFYxnLE^Phh^y8*5V(n5ytBSIwQH7t`re<$_g)^~uj{l0rIexw`qbStgn'
    'P3`vc}$qQLNS|Eho&sSQ3z;xqYFo^^BK$!?F$+4kxx+p&Rhb7>+|*6TJbO$s!T~S^IT0&%HPb1B5snV5K1s1v+NFG>`7JC#!koX^_Vm4t$>6lZ'
    'F%5j?j*G?a6AG<G3)6^R-'
    'CJDsH)_k@2o6JR8=cbw<9lWJo)4&>N@?{&#~HpJ*p0<hgVzT$ZfVQ5vA{JCf8v)g3^vdiSFi4f;Chdp9y9yws}T0$^2vtv4cegrk?(cAFzFvZY'
    'txq|n3-'
    'G|g$)$;ZB!zNZyS+ng;MyG7(RL3H`A;PCY1qo;l~9_!!s7a4TEtUQBWjcz2(kcp3teD&LD<e5}OF$E$7ueuV!`@}KuzKp#q6j2`LuMVy|>q!A#'
    'QRx^L9aFTp(XAQ*N@pVX#0QZ@QM|W`ZF2q7G*3xzwCzW+owJ6tp(=uapn@CD5Fxzv<WSy05or!Y=feVVzgwns|5HgR6;@~7Z-'
    '_o}Ej@YY&VV5Ri&$iBY^q#0teBQ53h6>EUY^aJ?oT3tA+`upVF2S~a-t@Nvl2N!m3wfDFQVaHG+rF``3<kwrKqJ%R~c%veW$Zy`8kSFG+-B-'
    'd4lnncZVMS*)uTmowMyTB>n1tXx<4Q_+P(0h0ne5H{(1)cs!}Td$&zEZCHIPb`6JX<E-'
    '0w<X7Mz8?S}Mjc;0Ap;E*7i{l!dkz+M*D^{zxw6}>vJ<Ielm8v5g#+AXj5)H1~t=--EMqdWla%l)lUj<hX#uXd|m-'
    'IyTa{unGl#j89bhYAhZdKRy5n*p{cP%g_I4cyvcbQt?T1T(YME+d5zNl#~B9W6ux~_flpGLD8?NXA<PcoOf$Sjj(Q7IuUE~HBHDwpxot^a9&g}'
    'K__6~dM2SM@i*^=+RKe#O^6j1;oQ+g-YK_y=zfOp4j*m7RG1X->tb+s39VqknHa`5FexsFdPP-'
    'g#%WxRiWQc=k;^!{W4}r`J|AaLwC1k*z@hl3){Lyy4Pq;lL3B9D3$r)XJ-'
    'N&6~CeWzAh%44bQMUbG9=lq}_KH99Fk5Q~EAyYuPx*DJ5NhnJqr3+P25X6g^;R|<_W&91{J!rW@@7RKOjH2=Phe|Flf-nK~H1byGW@~(^{Ldjr'
    '1-D0xRKek<{oh)3g+-'
    'U4j@$&r$Y+C0d&887O_@ykg0{h1E!f(G&sUrEZj27M&T6*hvzjTag;Ht^O;utNL25c2}=1X)o|E0`4%Jz^Lyl}37wBD!^4|AW#xiZc0L(a4zfh'
    '_Y|{|}SQJ<PY=PV-?-r{}pY`A$sar`v6;q`1KyqIKalPQNa_$RGN`^AA&<u&a4E1-72zqrIbPHF)0p5#ICB#ZHs-'
    'V0ul5tQyX=SQMWH952W0t$g27N)d9J{Z8veI6~;w0?9=R^cr=0B|+*64xEqE)<i(tsu%WZEOQL>=0Vx=PJve|w97;;qAEKRiiejz?75v%k|b@8'
    '72}|Vx7S^cciT5EVGHxFtk<vT&B~s8xfeHkt8JHd-D=~Nce7uc*PYW0k>m&v6p>-'
    '*EG@xT!iF^pFgyI_QJ!7@YqI!e&|*&Yhn*Djgszy4UF>|P<q0o$V_VZ^SEm<O!YeJ59TXCvllw_$<5AOt789$!8*v3J^1=y@AGyG8O;VIZ7U+I'
    'yepE1{*La;A=CaUU)1ENznF+IGeDF~$^rQUECw8_CQY!^>Y5awrJN&HD=)ttGFygzPI9an6>%3mOoZ^eduRLvyon=58h_XZUQg9y624>HW3je4'
    '_Sl7I8?0>D}WYzn`z0|SC^*-'
    '%|Ix#Tt0snlHDP^yrf?C5mM?tRZ<i1!O5VcoVhq^9O9^h^>ZPxX2PTzWEZUjDIc1<&hZ(Swv6`8Tkg3`7rR8u0KP=Gq|046?IWb=SXJZY`!eYb'
    'RmxkF{m6)gG?Ls_S8qp_-<BVHlJII`*Ybp{oM|59(-'
    'Pwb6l_@~A9a6wf#KAja*>lb9!QBPE06?I3b90Ki(gU$L>X22UtFu9uj0gC>NbPKDOtgOf-qJ?Tc>3YzH@p|~DGhFcyofwk-'
    ')AXhYsLSy7*1_}mUayhUi8=hjU$2IwnXwDA>ip}CnOJ*pJG5ql)#lzU<%A|y7=sSa3NyyAt=05|laDt2l&U-`s1%-'
    'DHahP^onF;WLLoN7%HomG!ThG;ps=>b$<jMb*5I1CB|A-BpkZK6|I@FcFNBANW%P?{|I%mFiyJ`U-KQc{1C_q|R}m@2uvtN-ocgAUk)(#bW*0V'
    'EyRlKSVi;D)9e#!5+}u-niPa94LP|Xyb=)>6G3c!gA&URC{{Y_6$@%f&CC${)$;IXQ$?M-SYQ1xKaC-'
    '9k`~ZLVwRQoMR5@=iJtKk}y&@IV;c4qX-'
    'a(3t#}UNoqCI9}=3vFJhd~U6MbvtEOp(V~0a#p>Mm7!!)sff#IW0iI`XxJz$?w7!h_2Sl&>Ky8pRe~5ZPskgAr!TzC`iS(?LFsexzPD}-u!-'
    'gY6Sp9SL=+!=IaR!N&1y@DRr#O%pA&Vgo_XZ?M5<REX93hM<be^%kzVivy-#84yI|LrLb@QS8I~Rq^ziuH>risL=JCO28c-'
    'iRKH{hEgLN@YVw%L^6O3f(AT24x5i=_Km1!Z%col)#Y~|YvU&j8wCHJ*;Rbs5eYQfjxOv))_cY2!__+A*F~C*L{bTkws3Xm9h4D&mNApmw1}Ct'
    '-!amUp&H8fRF-Vr$*@mlgr`7(hQI4|dqlPr<IU%EvLtTpyw4!~|G6NitIy}*hUFz++>0GOA77^A~rgNnb=_&2#YJYKc7t7jaL)OEZOpp7OF5#7'
    ';-I);(mLdR{%4a&u-yA&5-|DOF-rf1SW31!cEx#}#!&+Kt;GngF8FgcKcV5U<8mq;tw9%rHD{3_nBr2mD74^-'
    '%CzR1JCh`S$v7XjPlREl4RnI1LQ~t!ui_K1BH3zn(!Tt1@1{aP|lglce6So?ZNzMpJ$lT^PK4Axqj!6<L?vmR2LJx`)4;s*elsZ`Tjkf?$T^ro'
    'OsMp-aC4AN)N-V-vl8p*)Q7giHl#Gc;F8DSE#amrY7fG7UkSE}~9?0os^9N5|sTKygt8j{&N=E4UEE6ugy_9KU0f`-'
    '*Ag^<LggI=oiU7VCuN#l~9Oh8Wm60wyOgV`nB|S#K6e*KzT}IGkBAAKJ^Ntj*rJ@Gmy+*tQjq1JxDLwi>%WGQPW79iKL?%OyKnCQq>AtCsmg|H'
    '1%ow1-!K$axjd#<0l}2^%lgBzGk%~vy@0#5nUh32VlR0>_uT{-LTf@HER^}fzP)>kt;kfe1@GRJkIkY^M;cRAk%eVpJ^A38|7B{i3N#w-'
    'IVH={@U`;#+={hAnRvR$9p_F*IqI}zEiq~pf>WhRh_Yq7}ahfhZdX+{?z8Qrr(VB~kAm|?>>dhOTyzB8<n1wnb+cUclVBbU>lh|)sG0i{Ao^2x'
    '_)lHDo#QaCt0_+@>h$%AM!zmo+Ze-~8f$D>h)^t0qrW(B9+fbosZ4nQ4N%PfB-E-'
    '&7&y8)W3fslrDWW5M(nndb@LRoY3qva;uuU6{6+o)V9pC=GrR*f5ct=B($WY^mS8c-'
    '*FC1Hn&ZZDkHhR27szs1sdw*Ugh#m!QG=jSt!Q(h?h|NmeO_I?>M7Qgd=x6A2mw*+ZVx}XF$U-'
    'DT;ctgt*%nPDKFboH*OY)xC(#mCbT)6!K9@o*7sZYlo0Z0jp-'
    'lDikU~nrAR1^JiN)<Yf4=R8&DmU;MtCn+Wg{L=dH1BSeI%Hby<_vbv>8_WYXbFB-'
    'jK4(9<*A$A2r=n1QRD@lS!0yn44)T=UH{E%ODt3Q4redNUYE-Ti$H<AVE<%l!@UVq(oM!%qigKLhdd@DwYG6Vlmx=g=ZZR2}tXzFtbi)x3CIdu'
    'UGELZdECs*4bDY)jdrN#WjNFrRS1e48O^?Dobn<VvXg~VmS7n1u(#$*J&KpH>!VdDNNlDJimOZ-bXdMcO=*kspMzMDM#|EUFv~A1Ck#RsK9?z;'
    'q)Oj6b{T1ks&|LRuVl(4Vlgxf4$H|O}32NLJ~8QXnd=}de@%PfT-'
    '@{3bV`Vz7uOCH77}GB5Zp!pY84$LRghPRBvL`I<|#Uv`tD;D$r?`ix@uU$T_oOX}vy59zm@TNS8C^aw2^~*`vZ#Kv#KJY;SaeSi^8Dg*3=9n;k'
    'HQURAmij#dU8X#C(q*B^^|ubk$0^OzErN<~(Ic&ns2V%A>|l|u`bFJR#Ilg#G_sg6S=D~Nf<E_W9P?~g0?g}DBH6{eBA1ddUMv4(NY5W|G&Fr1'
    'ioW`W@nFa*82f!O&;hrVk`<#L?+mizlA-'
    '4|*;Ru~z26R2RWrMWP^Vz|dnDU!z;otEkw>#5|=&d_&PcFBgoM63ogx==0D$?%Jh1cx*tGgiYXhb~+ftI>{bYPHo^6TY!h6|x~hD)yD`BCXUTn'
    'Cl|gtxT9`cnor$&zWzXtA2%K4U7_^CxtCOdvxS@<rtuVlq`Hn^<4z(Y2E2^*6{ueM}&R7S-'
    'hBJkzYS;zJBxeqWQWiJQnM=3;$~!wQ0~&z2AA>hV@!xQ}{{fu6`{ao_knqTGab{JrNIU%uWf|4;OmYy0=sq_@-'
    'EnMi|3l)$YU0*Q>7OqEV@NGHE!m@Cm?%AC#gE8<{~1;dT7&1tqAJ_G{;BRfGN3-'
    'gPN{{#RjLH_$H)=CQQwmLc8~=6W>gFgo?>;^M_3kXPS8G8UU!ycssWc}5ffzH4q6?I}Yy^ac2kMuqKuT<(!+yMMCX9_ksM1C)Z+TsmfaR-'
    'J2b<yP+9OI!NeOUB?LZn=?WSw>YcyN5!_%JxJ)Yuo*&DBiFfcz20gG@~_G)xTBP&JE^U*-'
    'Y7XE_4hk+45tyb12|jS?vc#RZMM9dw`7oz`cYESahQRYzr<?7oMwB+H8ENxr?BZvp^{84D+SPAswbikA%h}X~eRW{WqGPE4eJ=tAVg_`6_(?2k'
    'oJ4k=E*~#*>ZH2wfSTee8jHLM}n-?POAE3{N1#@XKibhFzDa!6O=6Y|#=W@CEj#^y*ay{pR+cCYoM$9T7`1QtrAsuMV5+Y=nnRXwejV1{-'
    'ob4ixq%2ju<HIm$%lPYj>{|IeKWwtvexL~agk!V)!U^ov_{7tbeheGAyd!qS<i<a`43HOgkKh_jsq@Ya3a?*8(NV3NHw@@{-GC3-'
    '!fUWYO*)_S=GFm18l>Uzjl;uRPy-e}n2gQblK>&>&ID6-VuYZ+Alsfha~ym^~i)B#Zlt6hh)SqN-'
    '*8;wd<O(AV4d5Kzm)dqP<>;88A&yUDQbW)6QO|y{?y%58Dw%X!#iQR+`tLJZ(HMA_2Ya{R?_o9NO3U_K`-'
    'rO6HZb}>8)2nOIe$KtU(S2b4oRnoPucuV}EOm+v^K`xlxuW<QtreOdqWc+M2<-'
    'X8A{kXWH`6rF3m@p!&*}v*OEGZ%zPc=XV>8x&>e;&~G1kjDdD6<Lk5OtpE-{Jajt>pO7x>x4pH_X*G<@@2-'
    'QVRL{e7GIMU>);#;)7l1_;Jb^4zZ?>;i04&V@-'
    '6G4y?&Bd_&KzmmnW)m!Qa=PIDB5Y@iYpKpBxm*xIf_+v6uB3hWiu*u$Nm`{ijrh<_G*%lOh4b2YUOHxhWB-S^`K9j-f+9EC8`-'
    'aEiv&%k9PxI>hU__|F7^e}(h^YvHPF+x`nJ~3?AiW03S}3|5M;_504}%E6Lmo<oWIp#XJ*zC%c#+3rd_%<>FC4BwW$2g8BXl>xcL+y{t-'
    'cX@>W?E4!vO;nVcymG+{5gto>hb)nq@>AMzMGCbedqWR|aUXcw~#^`wfT?)vNiOOf&SGGPbf^)`0opa0QqM|0ny&mg7=)VX&o9;WQZI`X;AhfW'
    '_H~EVwPGB2*dr@{@uBr&GMLfa{Acp9$4r*o{`ZM`5a4`}lwOy}ytDH{J55;gvtG|MnG6OpakA-A=pR-'
    'u?_CN_#K*R>yt#+4r#)^NA~kxoj88YR8mC@Y%?K#@pz#Mg%wjXn3a{931l~5q0PadIx@PG!a<CxUG0_Rb*2TNF89%M1Hn%G$O_eI1R##f)V;Se'
    'VD$hNW_N|`1vXc@!YeU!_i~xw^pxoFV3vpX*G>U+mZnzf};Q>K5w{=EJ}T@m>{i%!l|0WRAIogZJaNo%_c*rnqidtCdh|lsAZaK9HEMey#U<Gs'
    'ix$#Qo<9OKcUgOrloE!@+JDmGp69ou2Pdlw?m-'
    '~yon+$&{$J|8I6{C@dB^!M99BkVlHJhq`=E4PV3B2xL|S4T7G$v#Ez=GBW`3MyXdcEU!KpKbcXeT@Nk>sb{NpHsGqhw^@iu-'
    '@qphw`VGgUe!ee$@8j?Ndc$yv87&tXw6<YaGdJ$LqW>>_u0j&n=a(&Ue&pv@@^i(S!4d>CcR`rPA+H*v9USq18xpQ6l24?a;={njnp{vJq?z+f'
    'CEOjw31Y^+Gs*6p*>W^-U{zzb3WznJES0GccSUBPAA#8#g~)TK8Rls;@`AyJ0Jgf|3&$Z-'
    'Tgw0S|1c}>$;Us?PeC~;$ovA(KpdyO==H!g@5=#sKv`t?zp#A&iM5j|hh?gQT1$0=T17c-'
    'XcF&qR*l|VT#$P}%5lP5s3XywxZtf*wW(O5w34oLdLTra<st{O(!$HUSpX0EKvRoOY3B6uvzp?^!rHs_b5UL_13!0Gmx37nD(0U^BP%Qim2Pmu'
    '@_ffrnDJCb4VROFzyb`n3KK3OZE{Rh88VYvdPTB0whzA=jY`l8BG<=-Rf|YKwh2JPUadcH2qH17RR70#e-'
    '!Uiq#4E!E<D(8q~?#=vWi$&+x!j83Q|9%v}UP<ayCrkTa0YK$Z&<Hu+Vh!khi1MwEyhxwVQx4o%wysFs;RrUy2-'
    'R?>h^_zOs_g;3P^Q6i(TC(Ujq&i7!#Ro-'
    'V9NwK$=$X;x8;BHGyHCdp1mmy`#Jg5Cyez$?Ni;*G}RL4TTAr^o^pUIB|7tm{MtH0)E~f+rFtro?UaypF|HVMzaqqyRb?kt{WsW_^+P*_&oN2('
    'U5qRlrvj7W8pwxwue&@3vvhnh0s9)97QzO8^xXz&r8OeLCzEp`XvK$Zb;!AVjR<@zLAkfE_KrVjJJ;WqXf6gw;$7&**&4_wji?kzAY4B{ixBi3'
    '~4+U0ESGiWY=50Oaylt?(17KSGyRApGcj6j3>MB_7a;nsq`6GzyA@rE9X33MxPz_(m#R!W=Udn_4(FkURbhv{h5KX-beyOFp6;t)|~w0Owo$dS'
    'b4r4LHNhf`)*_uO|Z5I+67)tmfOHLoFIo$XY@t6hVumI`w!ZMg?ZANuq0&Da~qAYGNO+WHhA~;qh83Dy~thS<!0Q_OT9L`7Ee~pi|+pPU59%pz'
    ';5SSFd#QjiE&WBZ>aju<u-m(HfQA>1g(ZhBqH^T8OUK^PYRCtMB3UD8pP0ER`>dQVeJ#R*YLQFO6-iqET-$OJLRXYVF*WzU9X3-'
    'mRiek%xdWr#?&qu0W##l0IT(l=`FdM(~Dc*cVBDMK(KU0%&1M&ViI3UO5P>l-'
    'O(;XjQn*DIZ)zO~DiHU6H0k>ZED<F+q8|<&~W`hzSCWPcbzm%9nFqlK9Jv6QVS<;YgAmZY~KZjmurFEw_oB2!~G={Dj-'
    'z8Y)7tPCG#qryvzQ2y|XP0|KBBErmd-'
    '0I!9+o<0bGNG2W!vyMuss2op#p^o`RNW^eIwL4OxA@k{4tYM&W(b?@P0q5~%QEf0!p1{qonrut$5vQ+$A2rI?9JkCIzJa8!h&QJR-d<Xu@>xX-'
    ')As{TQq)ufeLYs``Gh|@FyU>G89$sm-Dj9wN~Q+^kU*2st?cckO5MwWwOC%GbkZzWXJhB=j5R1lAC9$y3LHDN1W4lKJ9G_Q6L~;5Gq-'
    'Y4BZMkbRp9WNtYPGIA3^{jnW8C^juZF5Zgwj%#wk3XO!)mCL#!7hn+P`xM=%*s5>-'
    'I<%>Y1QDjZKZpHG1+f_>x<Mw}`Kk*N_v9JSvAj@>&12~b4u9afo@w1200oz7ng=ehnKol^7*<T=@$l&%4p8JBeDOYAY{Z&{avXHt=vXo?f+<@m'
    '4v*yTN;)j{vFZto`tFQMQbV2>@4cqE)o9S%-'
    'mDmsl^!T!IJDY)A!yJvG+I{#nF6}$os=N6@74=<YB3ta^FsEu?~z=M<2sJNpxTcRl?@+Z>rC0+~&8YMn!ui_?Ht8~+12_O|qKy6OFS-'
    '!Gho9p2Am%*gIR_apf>}nb$5qs!Z*Cku(;~Gs&9nLb^%rWg<o?I=-'
    '{iPa|D7hY#N>rc#u(uG!+#as0l@K~a#xlX+*tDdNl#~)sFiY5^!?c8!Zl~2-'
    '*OEG~Ob0?3OBtdBH4*z@EvOVo8KHX&h7|>z%1fL6l$Q|sBdyheahG3~^ed=hLUjolKGCz*=Y37utVdwIs)B`@mPaQ=i6ogZrN96`wcaE#>H*8T'
    'rk>dD)y<{r+bh?znoHNWM-mpD)1a6nEN$u5n(G^6DQitlVD2AjQZfZAb=NK+bZ5uTzP(Ki;iNdt_3K_yjgxsbHV=(@$h`K``v{Qj1l~{UV@0(`'
    '`lu(dbZjMG0^GP^R7IY#M2|heh7+}H&ZbYAkAJtZoEyv6H-'
    '>SE^x&AUs&;mKyyFPV==>&N8$0&RvRt~!PN(rxuif_jcAuRh#&u${k+EfNPOGH*&Q~b^ZTG8YsJ^XcVvEMM(;?C|d6i@~1KuOHf-brv56J=EL&'
    '}zOB<|6;MZd2e+<{GLyb=i+dIerhp%8NhYj?-'
    '9<GTc=^_2a!vpVZs`AHkbFcIPLGF`fqE2`ZS6J2bwoLJS@9%kD%K{gT7{gEm^k&aa=j@3}nAw$eA`j4i|8E{ml;$|S)AKEiQ73tTLtI54m%@UP'
    '3kWqPO^hpI{S4jhoT5N>;qN!=Dbq<ySUU{yR;JL;{Sd3-`u!2|wApK9L4-'
    '&G1Bg9vfE!F`k?LOKLryc1Sg6+%h$dwYoy}k?1$NgRzj53V2_IuykEA8d2It2*psZekLK{A$#%JOuZ+mmCMnQvNjp@%(Fs2XsoY5j>U!!%SktR'
    '};3%A=Y2*E%2&hIza-lAsCDM4L}i^|Ee+gTpC<*|@Bmdj&LUrBhYQ`joM4SYL%gM1VT^_#c>9o{&eDST(5E_vwB3W+{`Rv1buSh2|Pc$AtD;L2'
    '#6QNf>-w)-(lN>%oiSVxhH7e@lubd(6b+G3uSNu@gEMCueU@k14$zrEPW2-'
    'e2q<o(erwmKups3!!m3N{ab3eBk(5qp+|%c8GegtCVvW7S4y?FE37xj<wE7;4;=OoMlEJDIG`*^+0bg9rl$#uo$PF#zr2OWV0@8?GQ${-'
    'LeDRU}P#RIZd=uSifp5i`cCnTwfa(<5%jn<_}~ahk?wei!CEA?g<s;Xt=7r%rdL$qsw?f{xXth;$g7Wy|_t$ctxu`lHL)D4-(--'
    '$FSij1ogdgyfEx7-+hvdvp|w8ZGqtMRPZnah6EqjP7I|rPp_?N?*XcaT}K)3<;_Ben%{-y9T!*-'
    'HZ?*Uawg0};64?zKhj^jzMv$P9hTd%oQ?Oi!<`ocTGwgQkd$0|;k^&r12bOJ&UE1&JG}3Erm{-'
    'sZ}jbx+A`UdR+MM+AX<`=5X!m@WQyS6E)0F*y<r`rP#g-'
    'h(H`4hgkSoo?~Yn|3@3L4`~E38|9)$?I?W~~3Er<aHhAwm398DZ2T*$qwfApBmHFx57lHh@0m__j@CyMx|Mvg_p!X+d&F1@qPxZ!XBrh+rm6gp'
    '_=eeP;#HVrwhj3cjIfK$hve;bTC#Jbo#Hiqk;(OQTiyH&RDt2^_`}>Lu+|V-VV(FeH277I2t-'
    'IcP6*sTdrP%w{RhYZ?JJG#&fA6*So_V}Iv5T<(=g9(y)0fz7?9}yX+cK)-'
    'DDFYbyeZs!kBvO;XiYcrY(Yj4zuWdEp)aO%1>6HeVO(l`z0Q+}ue;PA>RvdV0~FLen`Nf)HA)^N=|WR1W}0}RwIGQMXeA8DwLcZ%Z47^1q|v(y'
    't4H(1?>sjmo*`NpO*0@>P*|nuf$5FJRzu?_JFtT!oh>*<p3KHm4qZW2^j#4VwPKB7Lpb5f(j3Q#J@mB|#Y4j~#)f4D@dC|FcZC^{4Y(n^PN>w+'
    'Klo#*sQ#Mt+t1KN93WAGXW%Q6MSb{#UytJ3c$&>;zyj1CkBIYo$~p1Sw$0%dWIlMj0Y7Go8Qo&tCH`R=hd1GMY;1_RkF&QcdREkTtv>J8=OFOn'
    'siHTnbpAzKt|@RPT@nl<cMf|6z0BsYPp7fi6UaV%S&8&sf48Tc^7Bj_TUfB`#RM&ubux;<)P7l)Pvx)igBbsN<}#ek5c^Jj2X*oDlKmt!&-'
    '<6bWBsZygvqoYc37N+4fpck{O$2&@YmzNZ!)Ec$q9*Zeu++qs08B2SNMpA$8Z3@q%$2wu-it#LfnIq_b4!-'
    '#?x}qoTL;pVUeH@6bEd_>tfBlBW)jDH+vYsX`ymhp{EKS;HS4s7aYZ5!v%EyB;MJ)?x<5TK+gur&<_WFXlVF?YvCI!fQem8-'
    'mAfwnJ?6p8Y_aPQuP5;RP{Mp*N17YDWb$QUSNzkrQ}O1bbCUIF>n1yloc+c1l_ezsuAIW<n2r`Sr}D<u!uT#EyV;yzyxui$Es;OkLPh{9e#O_i'
    'w#v6Vz%%ZxKth1l@Y7nXpL^EOe<Zc$>(M4stZ*Ae{<iy)JBr@`@f%}hlyQD&=Qic#<n~?F$^%+-@(8F<CzVD=nzr^vW3K`#cc_`IPY-Y@I1-'
    'MTV1<a65iP_&c=>`?y9Wpx@2W#W&YA8z-'
    'QO*l2(w1Ln^5x3tdKkCT!ch;(!ULk9Gv45!2r#Fa$K`nO)7L;qAL*qeB<vupM(DVIST+!R(9M@kadmd9l>ohch2WzXBlxB&N@4#D^t@C8t*&N6'
    '<X8#c&80=u&8Zse+}@{BgK<It3AmJc6>%d6iPU>PM&wyn7}eX-'
    '@d`{33~O^N39#8!9LmW6tptO#m=rrt~L+tPaclDgr)+7dXT4(20JI?=e8(CYxShcnKa#fu}yqa!O!+gPG1TxO`CnaI2}pf0I^6z^|YqylDF;`@'
    '*)cDaQIOYHpS8(25J=eX{H9lCd?Tff|0gJa`)Zt@CUhfhsazfac#iam5-'
    'PAnA`y?~^ilG+OPo#t*9)Fw39p#;T1bm+ACs^2xH0VAy=4*=%mCHJUBAqFwX2ZJJnXym1RY7lVLBa9v$Hnv4iuZ)@3T>o90nk-'
    '54SDy>EOkRmZxd9pO#MS9b~I=YpFCC!1v;aD6{H{UkahO4c{I}?s}CD@rl8zE2}BRXM~T2Ov)FifhA&RV<KSQX62dbK*Jt0rpe?-'
    '~@xxYla4of5A*we>cKI4Wd4qZq@gXuR&M!GEjdX+@D$gY2?B1^uYKS|vW~!_{{+ijve7Kb3{L1D~rv)r)a=ybZ6eaTEMx#ShZotJPNH%^EWg3Q'
    '~2TxLtn-'
    'ecgN;WRUo))k@>2JO1uYt1+iYatq$IYGNEeoqo}d=`j|A^Ww071v@IX4E*HPPOX4ph)zdwXZ1@L{#)yuCESde2zu{F8ALl^l|I|S7wI(Oj-As<'
    '6bM}zdkA`>ZS{olxvj0Y-Zp9rb00f65qwyo@o=!L$%RV8c_0{q1B6mrEb@<4z_r*WF;MI-'
    'r(~YtjMn0Cca2a6SFJdtmE2DeG@_s1RnhVaJA&{rxImi=KF5b~p4}u{$Dh;Vox{ze&69(pI0MZMb0#H~+u23^Z5>2th5e6M=jWL0l(vysQu$k>'
    '_2$y-'
    'OVitN+P~B3w675+vBUXQnM)bnSdu6pqJVG)UCbfZcuV>o0U1HcstZ$K0Fn4T+mQISS!f0$0#C~+KF`%58cNG>Qlp_A5#J^_91Ywa+2EE<t9E`d'
    '*m@ok;o;OJtFQGy0l)`FUfhkAs+M@wL~G(k5l;|RB7DO1@JUcl+d-'
    'L3T~M)EM}Q;Vqb*k_CQh?fTTswA=UHkmN0W0H^J?w1B4?cAPX`AlAJV<ePrqz$Y8T$)oxPo{lb!8UO7ZI;o!wSxW&O&k*rG%`F@rIQvv|xO)t^'
    '1cZ@4?)e7S7l74MK7$~T&>hlkY>uy9ldzyj*1-)sJ|$Cghm;H5J)5SJ|lYJ)0kbMXS-'
    'Z3!F}2Bx7m=teWL5;58K6Poq<>esvN#ooia3DhjLrh~^BKSh-'
    '1L*b@<+GxfF2rK?p>*?7%dIgv(u5KRBtqsG(<C(Gnx6%#IpZO%9gL)%WLVOx}8qMtxnh%w(wbEjEde<BAGg)hv(+I{a>ioCPzCjzz7!Pw8yHu6'
    '=6f=o4U;a<-6UXP!%>syx&^9Lc7z!2x=3HFddK@$>1(9JVC6t6&8XA_<XP>HO%r_L)fbG_6oR7Ug|6zZw+@w^%Lxdeh@xzXi?6(}-'
    'UX#AjLBKO<b{BIhSR$zn^X21S`uoRi5J|rtZEhiCJjj(svr|kvz*)O83I!LmU(08|Q#C>bHgqK(LUPA}t<gFQLmIj5W+U@88ip$HO%87*naUmc'
    '_3aGe+;(8OYNZ^DV|kHXZgXRxbS>e<<WN!2c|e4VNRTosX;OT-Uhn~#%euju=dt4N+dIJrp)fiBP{)2RJU%&6v>8DE<16v!GCrE2ng3l<8ABt1'
    'eqXRTkePkyeW9=?tT9u8t%1IFsm&p<F-YabTf@>axy&=$03>pw>|t*n$DBnWT-'
    '$|Zv<WzG;y`*ri;8S(XiM(eXt}f;;tDGC`SoN1=deMgoQ8|7+g%ELw}e<2<k505X0IvxdtU+&sk-'
    'C27`8yW3XfPf<ncde6Lhx$UJQAn_N)NjtG8$5Nf4h(5fFqaj(nlZncgQ~1k91%Ks}i6v5fqD!b-'
    '@xR4u9Z60#t+0@^3G6h_x|Z2R+I_;UvmF?TV-7heT1;-N-|<&$6F0$L}@D2q^H`-'
    'q(nF^~6u`?PcPacgrgJ^rwHxRdT29@m1x8@f1v=%w3?l?fr%CIs&7A~kbTHL}=?P;oBVz9lXN2`r9ADGK}0rm)NgfE4s5P>WYrIeD%7@#gY`PT'
    'EiS?{hbL!d9L+Sy0qB0ONV|#Ppu=N(A%hz>|Q&SVtG@M(g4^>@Q^5G8{9r8HQSHtO@Itt<U&nvmq@1^G9)gZ9whHVv@4OmeNyOuuCo2EfKDr{E'
    '8qy!(VNz5A^X-Ui|zE6k<u)SDR#QV{~Fr_dl*DgmvkpFIq708SNFuhO#JEg1#p^IQX?2^^8jb`GIA5=su-V!eGI--K-'
    'r9mM2#Ub0sw&U{zhCAzy~6b>^TnfhX}32S;9E|FL^wo>keAB$pntLp8}iV>pN}afGE<$taY#>kpF4hJ{~ej6$B93GSD^x`!>lTC}1s8}>8aZJP'
    'xR%y$sK49%HZur*xes!~{-&7lCF?)mp>$L2vv>A|pA9-o!faQ%KA_vJwx@cWfY@8(r{7px@ci{1y(_-'
    'bIru;;QtP;{KwFB|G{Sv3#L(W~vfEhB=y%)sLS!R`j6-&+`q_E-1-'
    'j6sj*s4~31nIgufDv0`|q7x?cW3yJqoJ^@}4B}1A1SoW}fA{TgsWoSr$&}Hpx;7ogh(ymja+f2|zE%_eeaHXO6ZXzS$G@V1=k!m8Z&Yk*Y%}!&'
    'pQ*;nD$C3b*L7Xj9rgteu1Z*Cj8Mk7V}ds3a{DL96)f15@5SO>`D(1xmG8x>UHa;0bWl4ha2<qX<QeIHLIJh0v?IbKF+O7v#gguE344eX#lb2C'
    'HVSf#h><26Ao>eq4new9k1+Gas2kk~;*mx^BM=lT&a6?w>Kx!azl)bZ+FQ`!8Xg0IC1k}F8kh$xr`MM|F$w04W+vfe?cubd-'
    ';VTedoA;@6<k?J#6djqzrRpm&i59HxsxkIYr)i#DhuaUxLj~@Esy-OWHMa?Shg&Djq9q<q^({7u@OLxi7UmgD>*jyC+N(L^QyAOZIq<3xj%)XJ'
    'V)(8hlk-&F4lBMm@3X0((p1Y&blImS}8k*Tmi+UY_SF4UIJ@uvDgrFn&m`>hO#Mq3ENB-KyZ1DG!~T)x3WA?m*3v<HRrdy01dIM*#*_+w>clqv'
    '8>7YwL&dw^M$r2VYF&V3^U~xK@cL0{j!fDNusYM&+L?BSfSLZaJNMSEj%8HCz6BOIobQvfkiyrb{_Dw2RkP1r}f;x_)dotIM6?KHE>{^gS${Qs'
    'B@A+h6{?L^U3T==;6eGC-+yBO7yme=!2J(&w3riMD+W1BRYWdJZL>+KpGM{DgOFc*t7d+PnZsSNwsPpYvM-'
    'xhguv}t)ocXXuU4jbE+bWk6O(T0v8WC)cm2e=H55g#5Vo?6rs`QHua(kN6pSW-kRn8vA3|M1lXfN#NdG9^uwshaNZ3}0?%Pl6kH)AXLcrNEiq2'
    'l=d?-'
    'GF!jw_E8HC$jMfr~cU{GWL7RzpgkJ|@26r%n2|S_vb&m$=kPbs^nS>+JZVQ$+{pFzF(}XeyCs=R_0l#6Uo8V8JTaRiE6`X>lM0kGMH28@{0#?E'
    't8u(TpTr?f$sYMG;6g-PyP(6Y-'
    'LJ*6DP86DUSplmVINU6128+yXrmTS5xdMqva%767Zx|A}T6IV1N5oxfuR5dj_eBuWYF#*EMU*<L_E;G)P9eHD!4SMG%d5-'
    'IzSuP*oz><!31K6kk7UzXwHYIt)mOR`Qhu7TT8L|{5VRae{ql+Zd@`9~TJjrZa6=eLv$MqP2bd@O=`RNdCn~4Nw4X@vQ)Pg20uG1h8(9TPH33b'
    '(8Qx813Dj%QZwx4uSQf}w5^g4*0grnzaq~@(1wanv6sxCxcLTBK%68Py=SlE#VvYtL63yyXi-'
    'N#%`f5J{)B5t79ZhFH4%<`~IEo+d>};zchuJkK*e`o9U)1JL56)xXq{w_*2E^xAp_9nVN8~>-'
    'FyAshHG9(;%|LsgS$QgJAnw)9>h6>C8ZAh?aH&?Pj&%=l{^%-'
    'iPht+Mbh#&EsnMk$&o!D2<6gDq+s|OosfZ|zmb0SaciOv8&L2<F>34{!GC){>3?Rktu_jruWYMapun3u=AIx(DGhz53OBv20)Ofm?UJu8&B$TY'
    '!ahy!2Tmecd1EH-FpFb9rU9Z~KM-Z2wF54ia`WT3x2D*iV#up@T1zZ0d3h&;`qaZUqRrXSW@C5GB9%?}bi^$~qu6r-'
    'XWb<v1jfwF8J7mDt@#hF5LvtN}6*Ka|(!c>T*oNc^_A2WQs(7K*;^`-sW3`&V9;!2m-b+;YA%^h)9cRa|RwOn7%ZXk4s;BU0%%o4H;j%-}Sv-W'
    'Z!BpZ~tZzVy*dU#1x?Po8I={lpA)k{5NLv$!t^EvAkR`vQxF23Bk8D@7r5j(9yTU>uu+Js<$N6Kb8)Pg2Mi9{8>%VUkz=4Zr;OKKAZ%H{~xfmd'
    'd=O>*)hx6Xx@hU)?#kC==^saK!&DL_HmpNVuM%t*C&sxo!zBxV90g_7>Fc*&K9D#MBR`YLY_tkkvbUzB6E@Ch+lhs1<r69la4|R+m_cC_(pb9L'
    '#>3@XX;7PKySCv-&?{=z{)#?S^TI7>@le%VUK3~+Ei}*ZS7I~x5j`4W<x)C>CH&@A9ZgN8^wiCpE-kV-kO{@f#sm1Vb@SKWj?_`=(X1(+7IcT~'
    '8L;(gU@ClOeDxw)M{J>oFfd_*=@NL)v23O#RdAI_vzK;_6Uv&84pU3Da6z%Qo@1A^!*xMYl##Xlu4*wY){0hI<H=5D!AMx$cZ##7<xwrYt&R$L'
    'E&<-'
    'r|1`<6!9HY0$MpFV`K3vBiHsD{F3@K)jDnl(858ynrO~0y%lYF>V(O`BMy7u~(zS4F~B%hd;mZ=MSp;bYAz@S<B&G)zXjOQLU+O4RJ9d=#~?f?'
    'zbJ%X(dW<MbZz!(j$DSBD23NF1Ok&6^VmVDS)hH3GeoF>P}<+1!F(}O)Mb0_htNxSL?<FhHaq_DyNn-do%?V*bp6GNAM#bJYg5x;$Bps)gebvQ'
    '_!@hH*N4*pD%aW~|BwGx?&L`A*M9lOq+2J)9;(+X@~Dd<(-'
    'M~7RRD7h%Xqs~1yh%U1U>f?`f_MjyQAzlm`IG`3&j2aFTTS5Q0NmQyx6KsHaTdLO#XL8N1GR!n|9u9C*rIPOV65ypePEjeGj8QvIT5*0iNGW^X'
    'G+9CDf|Zz0n<+bFn{(z(KTm*0gFMHfOpYOH)jw`9kW);^f`K8vr<QssFHTnuw^}P_KqfayrYuno$L4W{b6xIrC*x>yZ%+dCB=by+`mv-'
    'S(;?@(lEq_yA#D;ryiL&>I&iSwiseLvb0y)ns-RSU+Wfem{;&Omlj9nG8}=+8GJr@7b63m#^Fe}D8|LE&<k7@8Y!ra516Xh{P<~Q)$HD%|&L1b'
    '~{^ln;!oy)gm9h9xeRhg;&I&t<1r8-`bHQXb6^=%Ea;l<4tK-%206!&;)c2ha<m-6s4%2f`o4-'
    'PxYAZe;u(UdDoy9udC*A%CUvRQ>w2HYT+A2b*Y86(*z9y|T>+!N((ofuPvATNc-oQC*1-'
    'AAvFSe`$tH(zAZU)PnH>wxZ+v?Z2AL<JE0Iw(dR!10`U)Pep+ZBH#UQ81*6x*kE5Ltg{_hA~ljplqO!iyEyXRmKTRl0&rJlgqVbL(X9pBM>edy'
    'K}>C2S*4Li<^EibG3SZ#1!~*t6-AFC{0)1LcU0cdDxlSBIxmtV{o{apA&~v$aHb<0_D122NYuxYgx%M<2I$cPMK7F{`%UF%$Qa6UPnZmRA^sJ-'
    'izZvg&<&U!HFqy-xL)a&-NDEhYrQWKOl8nzj_-'
    'Hp%5Wx&MhnOdjr%KThe<+56}*k$u6gq~G4(C-?FPOGfzn-b(rKI5hSSN~3ds|MTN|evkJfow!xUA2PSlcYN3znX!YR<8FDc-kmnj66oVA5{Qq('
    '^=hmBI8>>UK+E#7g`1%iKmg+4;qGUA8`pViys|LGZfToG?(gqc1-'
    'Jom93O6~P0U+ft3R$%Ogwx+v=%iwt4QhR>fz6Bc5?KMOCIhTCqEM*s1E{=>#Mq4#j{mJ8e{C1fS!9QY3NY~+v4E1&(M;Ha|yZ>EmPcl>%b=6Hb'
    'x(h_Kw&0v-=rrH94pdeV{7feNa(|>1{?uzrud=9yahXrW=p;>c9NDdtCn|QlT(;l#eF&BT1Brnp@VJN@A1mQTCwF?@eK8*4Y@YHoo&-'
    'u6BCLFfW5>Z=^TV?2f)OnCM*x<FMg^XNe9gl6WZ6yJkl5YQ;aa?3jF0emHYNb{#Bm<e^sk5vJo0t`=o@a1#H~M@_Td*B4E(>)XW41uLN{W`MoL'
    'ReQf`1uI<NuEGSrzNO2=H#lz$%mXHI?~P@SJ>0Eo8VcB<wsvT3&5!O!vGo||H_ih%C!xYr6{0jAHdF%H>`dXk;dpa&=~?eWR7d$N|I?uwPtmKN'
    'qT-ym(|nfQIO#=teQeYjcs16k8S3_H&p~K5MFE0cUq_Ow#E}mic$>xJ?B1JnRI`9*We2tJq9mXn`t?T)y1iTT^2rxIpfGESGe`BnYSL_U{HSt8'
    's2kv|IDgw9PP>6XnbJ8N<|eowA1I_y*s(?^Gf3K?7d<B}8Y2Qx-Ul@U-'
    '6HUVFng0;e{iapsSTPX9;RoyQ|P3Ww;X%4&K<puAJ=Nc>anGO(9$xJgN8142G;Jx;p}f6#6T!H8(A_CkMj6QU61KFLZ@dH*q1zodcND(xC|VZ6'
    'z-'
    'q<tte(%&2Nx1GADG|IWbryMVC;qKx*sjTOQECaNx9Jbw~1K#3^*k%Dijni<M=1Ox;=Jw<9R0>8)V4wc&WBizgIls6Ts<2TG%chssBbo)avrqla'
    '6TycO(?m97;gMsuie-j7${L`Vj{l`ftQ$^Px3?HHn1R-Zk&f;oz&Am2)BO5i7-'
    '{9&~SD#1!O1e;;i!|;Axhah%t5FT`;>wy?NOHOy4BRP3m(UWF{Gw|rY;j7K4uFy@Y`8yO!wxY%6ig?u10*zPfWs<^3uLRR>@bCu-'
    '>nuj7<FDxK13Z`G6%N~0okwQtPn$a{VJA^HLPXl;-'
    'M9J&>uXx0C5uk&lqb|#UD<2o@0z+v)>msdTVp!~wbW37^>Vt4!wp$B#=q!)KySCTe$ocLvb`Ps*TKjAlW6l7PJh?crWp{N7wCpG0&Q)KGFt3D@'
    'L7lvIvF>B&JIk9N19-u=k;OlM*MWxa{HrOlIy5{l0|1q7NxDv>|KY~f1?b;xv0??D1oN9^XZqJ?d_dytvX_cKfK9n{N+9HYIo-'
    '#Ws6gKxO0S1*oPng*x8Gc2o#HGJu2oJ5u~Th{oV9vbGx=UF?%TEhyZG7A~pE3t;xVjE=q{;m_XRrHUIJ3=KjgYy`5uHC&n4{ITgTMh7MHp@!`%'
    'Ee8CtbUNxBBPi+et9YY5R&jX*Xz53jIn_5W%69G@JY#scze*!grmy3%EbnB;`lcRs82nwhkaw!lx>TTi0Njp8<{CI@;Dszg^sopAq2a1c{aCUW'
    'ZJBsd_Z;UN%P0wPcA|s6sNZtd}G}6=27KcY4KW!fU)7UBb9_9wdqps}Jlsh0mj@Y!QA(ywKQM9p*#=BlbW)pNxnXNK}3M~{835&it-EGhLg7j$'
    'T_~Z6(n|o!&n3!8igKOpObaIgrid%|Hw)&v%`!ztG?1m4H=c6$lG`01Hs%Q%iBI;3yw>-'
    'w<{*Shf74qTTVnq?8MjtbCX3=pQ4atNJh(=+{K5cBqULdBD>A3Q!?da!7@c7zaR`nu;<!*7NJLDQsFtvqU?qWotP#9#4pHI-UomeEK{3*SMRu|'
    'hMJkQ~6HkqkBNOpfajfA@%&anyykBKlVHWi1t#bg|Gx~j$5Pfb6V-'
    ')`}z1%|rHuDha?f~JsE1*q}P5`TELS+Tq!HDcx&y2y&X+vZ{2;?}Bn+y;4fTAb(q;@g9Np{R5^>8!-'
    '55V3vf#>Jl<3?&}fbEBg$={hE(h`#A!$0^F>N=6q!GX}XHeZ)IIex+nkRifvq>!FNF;ZcMuS65@5!Yt|(wb<2?t&njqZSYIywyERU5>2CJIH0O'
    'P%efqzgQWg_^p8!-'
    'meR%CuhYqcT=?k=D$z*D?%TVZW*J`%vNMyu5Nuf1Aq1pN|Loa8*2`hB7hx9yfb5I0+KyoApt$!xfv&HHxw_%xfN2N1ZImITq7S!TWNUfMbwzVY'
    '==HDJV^ZO(T?siJ@FFr8=V@z@T~-'
    'RXL)qi<nCurClwGfXzptKvAmTzO{+~Ut56l7PLa0N9McC;Dq5H4XPdl5(OTw;WlLajEh<v7ita@WgEeCVHqoA6B;sa1r@<I9ml|hE|gk>>B6v#'
    '@*B!!?V|81Z3kqrlO1t0vlJoY*RuINSPUB3r-@IX$vPi#n2>MjR+j)fJW(aa{J1P!fm4}WWC^^GMt-6taoA;WMtvEG%ltle$NQ}V7T?K$ck-'
    '17b&G2;kNV|QLvZ;DWYdJ+pP$>C&Nmoe47$V{QAy3PH*Rfhy0-(E{r^b}x*=1cYNS*;ZJ-'
    'j(u5k>>5(@$!8vHrlmU#l9?1{z<k*2Gm{Kz}p=(k!~!8wY{hu`fduUlh6d64RW<wK<(xiATk_LY0Hf)G5Z&A^L~~Tn0@8i-'
    'ee~!$)jii_Bd_E<+wZ!CXb(N&1NRGbsdFLFjLtZ+={3>q`Y|st7UVlA)>j}pjTzRq(xt0mc|jN;-S(_?*~Fa%^bO@?$p*hFFR3-'
    '4Zn=ol6>`lM-RwL;H)>kgoDO3?ccX-7C}3i*?$#t(1kKVc!?me7j3^Llu3>-UnV_-rD6rvTWpDec+P?bebn~icP4Yq%>Y1JFy~p%MxZihm`Y1)'
    'vB%e#^&Sg?cJe?shooM}cd;D9JxZ1(rM;t2{fDei(;n12t;Dj<OqKGEfMj*z)IpzaC3a?lu<lzPGtz0d<TkzE`r@mg^Dyw|xN706L1zxe`30SN'
    't?R~MjuTcs4DdNGH0g}fVGKPnyK=lLta(Sp!bVL5mMQ|QGZG^OQc<R=Mr#9;X2p&6Yxxg7IKrXytuMsRYNw0;tPx)cHN&w$G}N6$SYQ5V!4+Gu'
    'd9}VQRjcU3_kE;y1onc%RflR4Ep*=WS@nnx)f5%jDLG*c`@)CNgHc0dF7zG&qH2=s?WJV@VHYjTL^HV^Ny-acdD;h4I!W0BO14fo^k!3Y#I^|h'
    'DA1@K+%wy1&wQ=(GC&s=ItQ1zbLa`rXDk*(o%1uy2(sb}q38VEEc2-'
    '>vFTa8qR@*=(JB{hg)%J5(JAbWtwwXvX9PFI=1c484GU^M2XOm+5$YlMQ`97Wr~GWib|=P#y#ZA5))%!a(5K6;0LzJveAFJxloqFe5WxNEv|xS'
    'U0wu>O%w9E}22W9;Qw)@K^l<q5$L2z$IX=6Ly^}%x{INcn4%Kx;nLQDjSfp0#v`uKBOs^++#UZvwa`hJmACmOOe#+*RcJdH3Q1aW?_S@Iq+mOZ'
    'cx?K}bHvQzaenOANm!k}et-gcFgus_K!`k1V(;He3u$7{R_))P>{6Ey*KR)6wkK&2e8+|38mfLGwKo1Y~$Hy>txw%!rN_7ip4gRdvj2^<1?Mi`'
    '-Sv(YIqF-=>a;G49{RsH8P1ic-TCG-pwdBQ3fX<^uhZDMZEYI!={S{_I`Y=qp_@(9xr31N}P4ky+N#~lUotuX$PUTK~*(QHxVdsN`fJy}lPzE?'
    'HlMjVMB6|1hC2FluEWV^+f48lW6C<6A3SoH3u)p1j9wM|N+2&u^L>^=%_8%;F#}7Ztom^Wlh8P)fJRMOd6E8=6_mf;w<OM=_FZT_E#<$mr-'
    '0Te|vno~VKdgZolRs!*!*OE2hTpFqZ{V-~L#zws?F2}zn~s!y`-+2@=_L@t5r7{*kt30nz0cI63_lEs-em0quM|DM%Dla*Nyp9D1kjI?{)2J~T'
    'P<|25_4<0Q^@T)Ct(t~-`ev{rs8RZ{QW9tKbr@HmR_8S48MUNu}ai*%fPL@Ktwd^PsD0*z1>6@D<jZAt-'
    '40=AzG%!B*9yPY)}R(IE4)}T8&YO96hGW5+B~NVdWVZ_t+e}I(&gfZfxcb0Iz|jckH35o1-mB-(p_(rtEns?#z-'
    '$+_Gzlc;;OUlhElW%C0Q9YyvEEH_S0tV*?`(<k&U&7fdQxlNYyRDv6qI?|KMlH8eJjh8bq7(_~LR?wz2Y76v827hq^4)OoM&2{F_GK500b;eG!'
    '3bkZC2G0tu_5x_d&+uD55&K^f6A9nU5ywrYF4_VY;(2oun$uTP%bnfV}f!WXL06m?E+tuX4bQ)#&L%%_NZ{j9A&nLIjerC_e@Eiy$DSUZhlp1T'
    'Alxj8HVo<Rev;rvEtj`Qu3)LAbnV;3EWX~kx{yefWDvIrL&=SL?;?anE&x{$oqSez@H`SkJ<i9}Sh!dPQkwFPm!z+B?G)Z)bM#&-'
    'E)()LDXoZphoz-NKVy1GA$|6-UW%$~;=<${<mUGKECKXxR(tUGnq#nQiM(vS|6{E(e<pgptb~CrTiWJS=Z=NtBvfs9BX0qooN-'
    '<YZ5;YJaK*iL)=az=4vpQ%wiR=Q_enN_|Ec>uhlu5tUW}80wE6<;5o92w(8?A%5QUa+r_;Q=i2pIZ$GJvx>ra`j9s=Ucxyv=2J8u$dYC7^>6nq'
    'W~&Nx#IqC;Y-'
    'WM#Ts&%V!$l{ELGtFLlFn+0F2)>6cFYFN2`)FzItu0ep(Tiyo#5Ev1&Jvk^jFb1GefZ@sRuR8)dk?A}D0vgg<huLt{0Q++hwxjQL$l`__j^Vji'
    'UIBg}~$%*L+1t@k2<u0M1Urte1F>Y7{wK5QKK(&rl*5HsMr<*$dN{by77oys({e+2qSZ(6G6GZ7xbQDdhjb<x`*Kq@Wz`ySh+?lYN<zAe?fh>n'
    'qIK0oUCWA^>Po`HknzII!A$vG=CeN;#TTVke+XeZdT~Z-'
    'A+ql(mNJif^%v+4LYOzXZT&oq#8$Q&tMQ6^bis>$SiYhx&2}^Q>vRJZ?<7DzsSIz}f{f&rAH33R!Kp#oApl~NiW%yN73Ut(Qo1*%K5KgeXUB}s'
    'Dmw8<%^BT(7Fm&Q`H<@Bd_#|DLCazVE&yr?%RJp>r_{#u#pjN1P^4YHf=Tf_@iPt1xYMSmwPAK%Ni^@Nq*fRa+YO4uq34*vH?|LGi(P~RIMh#E'
    'ZKWlaKh{flhHD#?OG!RtOhOBnh$s8dV20hAcOqa}<R~PS0I$B}mZ4(6jxe6=tulnArY~bQl*@vdsZ}L1NqGJws!u$yri17jQq#+?jD7+SL<d;('
    'vWQ)s5I5=zw_AA&r|6aZHA4xo)`&_vd+meRz2C9Ce<)ONS7KjBJglEqC_|#c32w3LaV88=%&VWPH%~Z7)U+Q0LXSH>S(yJ-'
    '_&HGwGR(>CywAmL2bpZ69V>J-'
    '%$*@zC3W0kwUKHU!<B5GGwzU`C3?C4Y%U4oqE{UFM?VHvPyo9cLs5dk8rNLy0Mb*@3u_NPhCJKY}yyF{q(W5nt!Bn8ZT6etW8aL8zV%iZb#hj('
    '3LQ`MjQ6)HhUba%2u<+}wt$(FpQgfQzJ*m_6ngKi&2Lf_fm9yaP=BEgb&+Ln@gG^*K<#M>(Ju#a-IvMALRAD*e@JfTT*B4g(nRxzQ9J`5)Jj-'
    '&|=gXW&C)W}Ax322r8R*w?%!{&K|B3_NapKtb2dpPphrr*)Fc3p@mNNVzdNKToAs%o_-iPTzYkqhQCnDG~-'
    'GiW`gjvHB_KcL}tm3P+o@a)1ZoO-'
    '}l0U{y&C*oAEOwmpr<ofsAc2Qg=hNHYKt!#ZWF|qtqWP=mv~p|RunU|TuB%?|2>~C&Uavs~<%e(&XfDNZSXGS`3L!<ZuuJEY5~iPC`{j8ZTW2G'
    ';z1XAdFJ3t`Axqd>Dv28(nY_A6%EQPNT1DLh4oDWaFKWrEr&@ub4Yh(Z;4f_lBaYResx239{soc^go^A0bbWe5`IA9P<6Zz80tn*E+bqvBxh!='
    's!r`n08b@Q5M*Q@@)sV{_-'
    '8w!Ez}cN@RoqXVWu?uUn;|QZ9joG_iYrx;g>hWb@krOhf%Tf8I8MJ>iE$8%+e{26o&cV+K*pFY9y~?IpRgWD4Hsm@OF1n){|ZD-'
    '+C@6ca;WE9;cG2#X&P2(V$ji53srDvmD<0tU93S9!l}eFv&eR+z3W1I($wwPQaV#Jqy)Xsz*>riH&K;JO*++A$0<bL3nJQ9%FyDNHN#OL=tnxZ'
    'h?TOT(wJLTV?;>2#{>+xybvL>&ib-A1QWK@!EYz9bIZCz%PYp1kU=nm<{!1oO&Ged9JX;8$j0-'
    '>0%R^9g_9&0bHi#aeo=D%=phOhmRszcozLQ)3Lh4yWd>^$kB9ro6i)6ybUeb)ntWDmx%Fi?yqZwzcMFRVxrwRzS#1HNt@ekQO(>$&f()To1Od)'
    '1SYWIdi5lut^@|~uB>d}{(;EfZQu8yq4=!roC7p2ccI8s7CSJr7kDvr>Ft$MgoOmsjrwz+4u=tBaSt&8lYmnAbGOU!ytSv;oMTV79oeP)uw$X_'
    '@jh2^C<&hyW8TKyb0C)#36X61(*J4W<a`=lZ{$#LV_G|dOxKj5ryn^VBD?1(}S~;<(y4zYiY1f44galQH>}AU)YbukTuc~9@1!5f5>kiH!2MuI'
    '|+NIq#9^v5o_*2t$FY7%tuwSc#Q!IZLKg!S1ebSB*TN-'
    ';XMtmgfPwLyGi2m1mxFSF)bj5*6m2L$Iv=sQ@B`CX<0G8nJy4s{Dl=m*YVCC20`P4EbGwf#pxKIiospC{&<N_Fl3Yrkx9A%dT#e_aLlQGM(_+m'
    '1i(G+|8V)#PdG}bRFPb^8EQ>9jyF9HUiM7YCta~|9wZDJZtT>&JcBOT^5oQyTTIxF2V<>A0liKDTLt`1T#yi+i&`YG2})z1W4i}HlPB43EFE(X'
    '{VWc62t)Y9eV#<<K1=i;BE<out4KX0|$8yn_Q=gBoU+tBCgg&qbQ1>HwLH^x8=*+GHjp`U+KFIgMk@PZProK}H8pFe76b@N0qSv#{VkiBuf2zQ'
    '*uxY7mk&mpjJdac05H7I!ibzF8*YO{u3+~JrFG4JHmQ+h2}tDMI-Avz%lb8bLT%*WQFQV4U5UxXgg;N>nbIaQVq3{<h;$ZZ&L=8~bv%W4S*d8i'
    'uVj|Zx$=~X};Cnm$-'
    '<92A}?Kr(_zD@gg;aEyEwD2FTIAV)(q#PTS_i@p<rd%D_8V7%Mlxj`R9q8ST&h2a>_Z&3{;Xpw$YQPRMahd3CH6t+UJr+wdU8k{sf)%W(?ut&&'
    '-XmHg{E$O{o%?k-'
    'An&A}fx~4FcM&+*#SE8yPUq+<_U;3Rus)bDMoHe>(Af<vH|vy&B+CRiOTSCc*8EgS&>z=`9Y*ka=qSxuntRj!6>RndCl*U+yN<rPK`T6bSziJ('
    'G50(RndE78wSZ?3Gg3i!37mpwLyzagvIIqr6)B>AgUmx|5ogb0zF|C(^GE7s8~2iuG*cuojgsxA&`$!1nl0EZge$?JhyPC9Q8dEpy96Jc*)VjV'
    'rZ1|Mc(p{*=_YFe42usn#ZnQtL#}#TpXpoOlL(^T2fe&?Q*fq2aX8I6yH>cg=HYB{Bv|E;>LO0bSA@Klt0Q2KwgNjS@^Ume2koj_JFSGEbM(c@'
    '@y_1P*2&IxDy8^!kdB7ZDOT36in+WIFZ$Pmy={}^+#QZ*Ikd0y3o|6owpalw;Zz2=k@5_S2mN?8O$1L`p;u`vX@6`=zzJRym?fc`hG=~0{OPd?'
    '-xm)?7Lz{cwJo#$5`LAVe<_Et-X?-'
    '<OCDTMv<4Z8JJgh_8npw|=zcA(+L$AQk$*12H19gjLe^`gi~q(Iy~&7%<K;~1ZZylkuY#Ru@R%?e3$l1xv7VjHsjjh_OilCX40#h6DD&Ptnn!q'
    '?Qdhz!ITIbf?GEE7ylHM*1{nULHySB1%a5Uk|4>J^cmT7e!PvCnNfxUejCmF37o3oM4`Qt;9h~eqHoatxSd)23XujB1wH9x;2)5Y<J9Iv_oHJZ'
    'TUIfd_87nTeMcmD%X+JS&+-'
    '@hD@dzy=s5)}0ns1z6QK#w1{jn#^{s=@{d==+cu&QHJ25Ly?$;<uCtCgX8x__lGWaZSACTXADd+eu1?J49XXWqm@`j;|S#+|6p1^x=YMv)CFq&'
    'fV{MYPe`Jyu8G$f_FX{{W|Dj4nUo&j>nl?I4aY$S2Hk!i`H(f}L-ttg>R<RTZhlW~O^+7J7*YEIQHpmK_MI!?Et9U70J~?fr?;B-'
    't+gwU_Ky@VVY@<!nmy+TN1NN!xoBRkL@h(hX_eSI*z5Yy~e;C&rU@^n`t=bUf}DMwmPUb<Tw+e<DV0fW@<C3zImk?OnD7GU`&9z3B*RtK~<(?W'
    'emQ?yRa74+gAywe48Gr4%?JBXO^TQQIZ7P|>OtVx>9jimg`dw$p>7kGmiDH}_H!jG#^pP``o~8p(`TIVxIhU(<TwT=$i&R&)OP|2Gw`|ESXS?<'
    'rn-'
    '57uwHenR@h(G*+>RCxV<gpWchh7Y~s+GD~V_yshhZvsYIAlsJ%MpFOV`Zo9=^}iFhx*R>1Ab@^&MUEV9+#bb{>%}~sB$uq@I<T~bXoU4n!ymt`'
    'pu74>;pxi&ha|*>=LEXzStns0QV$kqzm;s2qTK8ybE28I7GfCfw_;JH6hsjQ;=dT8=(G8Rtv!LvXi>hG{JJ;mF9D{s=cxKh7x@dB634wcT;UCw'
    '>_GdibqhGvJq^VBzkS*{!VFpI@rTXBopk5$I6w&6OU!4u<je_S31Znr)Tac0)vtjMM^7+0NV$5I$F!wMeT7zG*mXL47juj(+3xq}%W*mSCN8bM'
    'aCx-mz-S(?;Z9zL=YEz*&pO8_ztoLaN{$O&vC&N;9pD`+{BoIJF4U@JOmAclGu-'
    'h*zPiPZE^HUEerCCXnF|C;w#5i#W!DWPW@So)W^!X<@o#1~jQ7!-jVEJ_wgQ3jQ?ur!*(2e8J+zU|y)z;r?{@u|)-9Z-'
    'Zm^teUPV?tz}^C_z1S5n%aScZ{s!1Ig2Sg<a`2i97#wP#fAcMrJ)Gen;cQvL#tazfTs=LO?bnbGRfz8B=G#chIXOfzTZZDZzh8w;9%^2nE<idy'
    'OTs-LRG$LFp<^f$eb(^<H?=9RR>I*TnB^jm-22P$$etcHlX8;sxip5orPwUOJcqf={%5$9YawK`2HGF~?&68p%tRq&c7egANZ_<v-'
    '#A+mbn(Ito7OugoOA9#$WNw^(UWG@2Nu-_ROMBMrz0#Gw%;fl4s7CnjHyE<J`r0H>=(+qg&Iz)IM~WlCIrzG*uoZCe&@PCdwbtvV)|rFHW2s?P'
    'ML}uG^+6nn@4=Q4COM<>-'
    'l?WV+qo$t29K`xmU8E_w&1|<98x`PkGePzp8R@@M|g$(PY5Ms`9(aVp5nmQIpyFOx8U_wSE~DOV=^f4#Tcqj{1Y~<|S<z`;~P)84V_5n(I%2`|'
    'J8_*zY!47teVJxR4UH1iSH-hR($@#%)JDmTc!*?VyAan|K9oJR%lFjT_H2@i~BR$#O|pgI*elVK~U{veD#*g2)+pIj@xQcd9+hthI+|bi;oUgS'
    '`i2ur;5rZRH~tF|j(gO0n0BtLp}zNeYqT94eg;I=KDz`WnAKL$4a$_Xe5Xf`nt=u?Nnf%3{VJlo(x3WZ$>GFzXjx(8j6iNwP4p!AX0bJ(T#p`M'
    'zii{L!2c>Da_U$AyUI5{$LE4sGG^;n)oVE+Om$0mo(Wz9p4QJn7;>P;W{7`N5%U6wdo+F^0EPR_gHJY74_$n{lTZzk~mG;&<<Sb89boAh>PqXy'
    '-w5_r*_4T-R8P_r!TkN0;`B(WONahwnNT1?`~Lc-MI`p?6_I?-mk5bPL&xfu3>6bQUH&kT=sohHgpK({KWkC6jstPZx183CZ02DX*4315w*cq-'
    '&Xb0*w9aFxDaV%*xXMdk`$W*&~bzcCUB^U-'
    'xdRPuJa{VD?k4=WKj?jaGK(V(!`6GiDDSjbP%vgV9r_%c05xVH^(K=nCB=JBU`58?ntyY32?)v<H0`S>`@g<);_L<3QJhLvZGY;Vc`9BbgXKQc'
    '*AeBKHFaykkH^Qmxvel~<<~&<5{%=bRuaXIJqGh3{+U_}>Yx6a@ZoOkuk{3~6AGc{iY7j>uK5`Xz!ba|Re2w6Q;&_6ZW^_f}K|a?>o!i_M2+t7'
    '_VR8*ExapxfJ#E~vk`QZpeyJc(jVQ$YGYIrHGOr7pJy13f=wvhbBiw_9(WEf;{&YBoACY8|f|uj6Lp_1jgHR-'
    '^;0HQw6Rq~1g0yf?k7x{jq(vW6)z@>6DbPIhS(^8hN}*SwsNTCzZgqoPbS!@EEL1_e+Q!#Oxm0_{!}*xYr*#J5I6s8PTeht`{gF%Ia6td77brK'
    '(BQC5k%dRny)r?6WBxtFys?LY2hrUb)+*9Q2Z+>#Iq1XXtPt>O(SZrl9>4-d{W<bKtmb6zqr7=2`7MJNMEbOrN>DU>%XXdX0vz^!-'
    'hPb4)Uog0KbgxEno<pOs=9!<oSI*fctu^0+KRFu!<^?!^dwuX|Om0$q?KNpE^dzcn_em$#^yAJX$G<_w(<Zz#QF<zSrEabROxg=ZuLFL4)zJ0W'
    'fqvyI-'
    'NXatxJuPH{rYPr!H4AP!7TCLRUh&Eow+r>&ucV>r}GDV^>lI_it&GZPPTIP|!@v7r^RbqzYODdQWFQc&7N_>@#Zj#E$aQtZFO&7-DeYAgo-'
    'qV;7p5*Ir?4dG+Tjv!}C$DGz1kkzl7aaU{a`@XxipRa3Bf%`0Ugn7qqaR2vuUas@mw7|aK_kdyc5QXy-'
    'IGqd<pK}Kd!2aCpbdB8KYKCH==^%}HLE4_mz=F}!Pg`oc8+$|E9vph-mfP+$Cjq@>&GMfvjsW|Y{nH!%1*e}tKyyMoP})4EVGuES<jjooJdvbO'
    'PpdUKC2;uWp6yV#i>pT2c=rB`DuQ=+wNLpnB(nGHRvt<E3A<H$?R7I@KH7}omvJ4=oY3JasbkpJi4<fWy*jCR-'
    '}Oy+Y;stazfd#to6r%8|{uAM;4Gle2TR4Mw_XUq<Et*+6eT9Y|>2F!uqFs+`_C%7Uk!%Kfn;O=A!F9BNL7~1kGYJV*D^2YhGYr_!*2K?0Jqc&<'
    'w*4y;Fm5Kougc5LNF%ab*yVyKG7}pBfAVQ++lG(6Ei`uQ=LroKAdkPVVJuK}5756dnv|+?@S0jt)1EcJ@!|+aHfP2Pm2!V9kX6%7yf9D>Cje(M'
    'I!qbUwuNd{dZ2CvE#(>-'
    'BqeXRpBeaF!9eZz*~1l8TtK;tI+HJbSQpxU3dFD5NJ<aVKtOwfAOcpnZbTGEI6hs90o9CD$&Id&0$*PNfm`ud@DElS;J?Yif9BP;l-'
    'Lj&<VXw(_$m1wFmEp+9@4r(qQOcs|&C$Xu`pX8sIL^0eiiXB;$#_L}h}>U2S4Uk>^%{KJOEq!7>bq8&me!K>1H04HqA-'
    'b^?Uh*j#uGlB`9qI?<Ks^Z@^@9G1PeJ0_C&L73XWm!-yYU=Q(sBOwg!itqu2gNV}>PA)jS8^syt$fiEc@(Y-'
    'TdS(6(k)uyT`J!T$>cBr9=;bFm2F}RkuLJs?QyPmj=L1}560{wax>bRT21^7gS6#Tq^<)9r;DO{e{44+vH`Z6|M!3YpN{;|!9Soj{{_FmpKbN$'
    'Pl^2M&`g9W$<ATFI<4^a1EYhT5o81$JLGM{zoUrFr!3)uFHywam&H>&;3U>wiLs^#I4g}Bv$V}ytgNwTu?A|Qh1%#{UK-~IZKF-'
    '>nB=%33cY=H_KgEc)icG?0otk{@<SD#YiRZB`loQAQEC?D`mTMZxFD(H^prk!MvGpe;!PY{(-'
    '<^CoL=*+Xr5I|!JeyCp4&Ed$uy}C`yg6ox2R!Ny`(}0(+pu`fQfD)<>2IA&e`7?kf~5=A<c*~RL+gxS8LLcH}F@rLZ^D^LUdEseH6D~nzR|R`n'
    'fm$s+XQ)nscUE0r6$t4F$u&w3<ap4~=OCe@CE~)V6f>K@%ncD`pIrOPI-FM(0iOzm9Kc#be!Rx0Ll8wcBXs12<YFx50?C!^=uI)IcVG2|&P^9l'
    'CB$uGHT|4^7y6O1MYiZ!I^)+B*%Lp@$csJ|s^S%cxN4R<^C{Ksb(#5M>@61GYXJjV@xd0w{9qw7JGQHT=X~xel9mWSQ$LT2(=vv(kmtFsi!RBw'
    'm#h4;a+d?)*^c^3N)r64MmT9BFDD3AMb$PA7zG_~JLZc2xPH{dS|1W$kwVZT7a``5}9qz3IJu+j(=5wa@!+d#(PU{llAg8?FAE&b#*8_W60M{p'
    'QV^?4sZ4T(o-'
    '|hI_`<;#2{tLfNi#*)gQTftu_zX%gpjmHV@%qJrg9H?NaQ!n9Os*&;D1zk5>Y8jopR%(w{4EX8t_4;y;YDi}+vCDVv8MhMDTrL~TxR)o66ychx'
    '#923UxaIF63SbR26GlqO`#yL&S5e^Eb)iet<(xYq(1DGQH3_b?^moU1RPciAJcYQwSRl4EOWK9h!fQ;{rKszhc(DBHo7tuz6fkc&VF-'
    '%^QY^M@7FwTdAjMUCt<}e@2%vAJlefg|zZhlj-'
    '4|YpUh!!Pj#|>#W1x0E>3ALLRtj>zo)@M;faUR_FrZ{n6Fn6rAeKW~tbzKNE7qFjuHh?qYEheC_odo3IjmV{#KX#DezKSnEy9U9)$H<1Y{3jPP'
    'Xcva{sX~_ZN_TwINK>VWr?~is_?Uh;Z$f9b{Oc%#&w%3mi%SX(NImEm*qp8B&wQh<?BSIR_bpx;N)k4{z^+`WHCO}_3IslB41ndls!GK}`qrc!'
    'XJcH)DQs@Tp}2_^xm9*Xo{rJv{7V=9Baf*n-L4|s4_}^C;RS+CUS?yoe9Db0+FalTtTWI-'
    'CbWrGZf6&7D+QCs@o%3#Z65uz8;vIS*_4r_8FcbIo8c|h9K(i8qEl-(3|xrWkMR0AI68}OxaM6#ot;^yY<tr!HGaUDM0ndVh-'
    'MRQIVmd)5<23IhCN~S4^A*tEynpi>h&pwfVMwHz44<;5d)%faLcQM_JfAoldoREP^M%MOH=6PG$k8<Dml@E2LD(84>va<U;'
)


def _load_reference():
    """Load the required inference definitions from the verified reference."""
    import ast
    import base64
    import types
    import zlib
    from scipy.special import expit

    module_name = "_fm_frozen_gam_inference_ref_" + EXPECTED_SOURCE_SHA256[:16]
    existing = sys.modules.get(module_name)
    if existing is not None:
        existing._audit_embedded_reference()
        return existing

    original = zlib.decompress(base64.b85decode("".join(_EMBEDDED_REFERENCE_B85)))
    digest = hashlib.sha256(original).hexdigest()
    if digest != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(
            "Embedded frozen GAM reference checksum mismatch. "
            f"Expected {EXPECTED_SOURCE_SHA256}, actual {digest}"
        )
    source = original.decode("utf-8")
    module = types.ModuleType(module_name)
    module.__file__ = str(HERE / MODEL_FILENAME) + "::scientific_reference"
    sys.modules[module_name] = module
    try:
        constant_names = {
            "N_D", "N_T", "FIT_T", "D_MID", "D1_MID", "ANG_RAD",
            "CONTEXT_NAMES", "G1_MAIN_KNOTS", "G1_LAMBDA",
            "TARGET_SMOOTH_LAMBDA", "SELECTED_TARGET_LAMBDA",
            "SELECTED_G1_LAMBDA", "EMBEDDED_REFERENCE_SHA256",
            "GEO_LENGTH_PER_CL_PIXEL",
        }
        function_names = {"prob", "predict_g1_shape", "_s2_of_theta_hist",
                          "_make_measured_length_context", "_geom_joint_from_1px_count"}
        body = []
        found_constants, found_functions = set(), set()
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign):
                names = {item.id for target in node.targets for item in ast.walk(target)
                         if isinstance(item, ast.Name)}
                if names and names <= constant_names:
                    body.append(node)
                    found_constants.update(names)
            elif isinstance(node, ast.FunctionDef) and node.name in function_names:
                body.append(node)
                found_functions.add(node.name)
        if found_constants != constant_names or found_functions != function_names:
            raise RuntimeError("Frozen G1 inference definitions are incomplete")
        module.__dict__.update(np=np, pd=pd, expit=expit)
        inference_tree = ast.Module(body=body, type_ignores=[])
        exec(compile(inference_tree, module.__file__, "exec"), module.__dict__)

        # Verify the embedded reference region and active numerical constants.
        def _audit_embedded_reference():
            begin = "# ======== BEGIN LOCKED G1+T2 REFERENCE ========\n"
            end = "# ======== END LOCKED G1+T2 REFERENCE ========"
            if begin not in source or end not in source:
                raise RuntimeError("The locked reference region is missing")
            locked = source.split(begin, 1)[1].split(end, 1)[0]
            actual = hashlib.sha256(locked.encode("utf-8")).hexdigest()
            if actual != module.EMBEDDED_REFERENCE_SHA256:
                raise RuntimeError("Locked G1+T2 reference checksum mismatch")
            if (module.G1_LAMBDA != EXPECTED_G1_PENALTY or
                module.TARGET_SMOOTH_LAMBDA != EXPECTED_G1_TARGET_SMOOTHING or
                module.G1_MAIN_KNOTS != 8 or
                module.CONTEXT_NAMES != ("aM", "log_rhoM", "S2", "PC1")):
                raise RuntimeError("Active G1 numerical constants differ from the frozen fit")

        # Verify the reference defaults, then activate the fitted regularisation.
        if (module.G1_LAMBDA != 0.003 or
            module.TARGET_SMOOTH_LAMBDA != 0.01):
            raise RuntimeError("Unexpected numerical reference defaults")
        if (float(module.SELECTED_TARGET_LAMBDA) != EXPECTED_G1_TARGET_SMOOTHING or
            float(module.SELECTED_G1_LAMBDA) != EXPECTED_G1_PENALTY):
            raise RuntimeError("The embedded reference has unexpected fitted regularisation")
        module.TARGET_SMOOTH_LAMBDA = float(module.SELECTED_TARGET_LAMBDA)
        module.G1_LAMBDA = float(module.SELECTED_G1_LAMBDA)
        module._audit_embedded_reference = _audit_embedded_reference
        module._audit_embedded_reference()
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def load_frozen_retention_bundle():
    """Load ONLY the sibling numerical G1 (30-coefficient) model, without pickle."""
    model_path = HERE / MODEL_FILENAME
    if not model_path.is_file():
        raise FileNotFoundError(
            f"GAM model missing alongside the inference scripts: {model_path}")
    digest = _sha256(model_path)
    if digest != EXPECTED_MODEL_SHA256:
        raise RuntimeError(
            "Wrong GAM model (SHA256 mismatch). Expected the G1-only "
            f"portable NPZ. Expected={EXPECTED_MODEL_SHA256}, actual={digest}")
    model = load_portable_g1_model(model_path)
    if (not isinstance(model, dict) or
        model.get('storage_format') != STORAGE_FORMAT or
        any(x in model for x in ("G2", "T2", "T2_spec")) or
        model.get('format_version') != EXPECTED_FORMAT or
        model.get('selection') != EXPECTED_SELECTION or
        model.get('source_v08_sha256') != EXPECTED_SOURCE_SHA256 or
        model.get('input') != MEAS_KEY or
        model.get('training_reference') != TARGET_KEY or
        model.get('n_development') != 2500 or
        model.get('n_parents') != 35 or
        'G1' not in model or len(model['G1']['beta']) != 30):
        raise RuntimeError('Frozen model is not the selected G1-only N2500 state')
    if (not np.isfinite(np.asarray(model['G1']['beta'],float)).all() or
        float(model['G1'].get('target_smoothing_lambda',float('nan'))) !=
            EXPECTED_G1_TARGET_SMOOTHING or
        float(model['G1'].get('g1_smoothing_multiplier',float('nan'))) !=
            EXPECTED_G1_PENALTY):
        raise RuntimeError('G1 coefficients or frozen training regularisation are invalid')
    core = _load_reference()
    if _sha256(model_path) != digest:
        raise RuntimeError('Frozen GAM file modified while loading')
    return {
        'model': model, 'trainer': core, 'model_sha256': digest,
        'model_path': model_path,
        'manifest': {
            'freeze_format': EXPECTED_FORMAT,
            'selected_architecture': EXPECTED_SELECTION,
            'total_parameters': 30,
            'source_v08_sha256': EXPECTED_SOURCE_SHA256,
            'storage_format': STORAGE_FORMAT,
            'original_joblib_sha256': model.get('original_joblib_sha256'),
            'G1_target_smoothing': EXPECTED_G1_TARGET_SMOOTHING,
            'G1_penalty': EXPECTED_G1_PENALTY,
            'corrected_quantity': 'diameter_only',
            'orientation': 'observed_length_only_no_GAM_correction',
        },
    }


def _validate_joint(counts, edges):
    counts = np.asarray(counts, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)
    if counts.shape != (250, 180) or not np.array_equal(edges, np.arange(251,dtype=float)):
        raise ValueError("Expected raw NMS count histogram (250 x 180), 1px x 1deg, d=0..250px")
    if not np.all(np.isfinite(counts)) or np.any(counts<0) or counts.sum()<=0:
        raise ValueError("Invalid/empty NMS count histogram")
    # The NN extraction creates integer pixel counts, never preweighted lengths.
    if not np.allclose(counts, np.rint(counts), rtol=0, atol=1e-9):
        raise ValueError("NMS input was already weighted. GAM requires UNIT counts per saved NMS pixel")
    return counts, edges


def _context(counts, pooled, theta_rad):
    for field in ("measurable_area_fraction","measurable_centerline_density_px_inv"):
        if field not in pooled or not np.isfinite(float(pooled[field])):
            raise ValueError(f"Missing or nonfinite NN-only GAM context {field}")
    a=float(pooled["measurable_area_fraction"])
    rho=float(pooled["measurable_centerline_density_px_inv"])
    if not (0<=a<=1 and rho>0):
        raise ValueError("Invalid measurable area or CL density")
    if "total_measurable_cl_count" in pooled and "total_image_area_px2" in pooled:
        n=float(pooled["total_measurable_cl_count"])
        area=float(pooled["total_image_area_px2"])
        if area<=0 or not np.isclose(n, counts.sum(),rtol=0,atol=1e-6):
            raise ValueError("Pooled measured CL count differs from GAM histogram (no silent change of support)")
        if not np.isclose(rho,counts.sum()/area,rtol=1e-9,atol=1e-10):
            raise ValueError("Pooled measured CL density is inconsistent with the NMS histogram")
    ptheta = counts.sum(axis=0)
    s2_count=float(abs(np.dot(ptheta,np.exp(2j*theta_rad)))/ptheta.sum())
    return {"aM":a,"log_rhoM":math.log(max(rho,1e-8)),"S2":s2_count},s2_count


def _check_stage(name, data, shape):
    out=np.asarray(data,dtype=np.float64)
    if out.shape!=shape or not np.isfinite(out).all() or np.any(out<0) or out.sum()<=0:
        raise RuntimeError(f"Invalid GAM {name} output: shape={out.shape}, expected={shape}")
    return out


def apply_frozen_retention_gam(bundle, hmeas_joint_1px, pooled, one_px_edges):
    """Geometry first, frozen G1 on diameter ONLY; no corrected 2D joint.

    The only GAM result is corrected diameter mass on native 1px bins. The
    orientation output, if used, is the uncorrected geometry-length marginal.
    Predicted maps and 3D GT are never changed or reconstructed here.
    """
    counts, edges = _validate_joint(hmeas_joint_1px, one_px_edges)
    core = bundle['trainer']
    model = bundle['model']
    angles = np.deg2rad(np.arange(180,dtype=np.float64)+.5)
    ctx_count, s2_count = _context(counts, pooled, angles)
    geometry = _check_stage('geometric length from NMS',
                            core._geom_joint_from_1px_count(counts),(250,180))
    count5 = counts.reshape(50,5,180).sum(axis=1)
    length5 = geometry.reshape(50,5,180).sum(axis=1)
    length_d1 = geometry.sum(axis=1)
    length_context = core._make_measured_length_context(
        pd.DataFrame([ctx_count]),count5[None],length5[None]).iloc[0].to_dict()
    shape,pc1 = core.predict_g1_shape(
        model['G1'],length5.sum(axis=1),length_context,core.D1_MID)
    shape = _check_stage('G1 relative selection factor',shape,(250,))
    if np.any(shape <= 0) or np.max(shape) > 1+1e-10:
        raise RuntimeError('G1 selection factors must be positive and <=1')
    corrected = _check_stage('G1 corrected diameter',
        length_d1/np.maximum(shape,NUMERICAL_SHAPE_EPS),(250,))
    if np.any((corrected>0)&(counts.sum(axis=1)==0)):
        raise RuntimeError('G1 invented unsupported diameter bins')
    if not np.allclose(geometry.sum(axis=1),length_d1,rtol=0,atol=1e-12):
        raise RuntimeError('Geometric length was applied more than once')

    # Scaling is ONLY for plotting relative SHAPES. No claim about total 3D length.
    n_raw=float(counts.sum())
    geom_display=geometry*(n_raw/geometry.sum())
    corrected_display=corrected*(n_raw/corrected.sum())
    geom_d_display=geom_display.sum(axis=1)
    pgeom=_prob(length_d1)
    pcorrected=_prob(corrected)
    relative_implied=np.divide(pgeom,pcorrected,
        out=np.full(250,np.nan),where=pcorrected>0)
    curve=pd.DataFrame({
        'diameter_bin_start_px':edges[:-1],
        'diameter_bin_end_px':edges[1:],
        'diameter_mid_px':edges[:-1]+.5,
        'Hmeas_NMS_pixel_count':counts.sum(axis=1),
        'Hgeometry_measured_projected_length_estimate':length_d1,
        'Hgeometry_histogram_1px_display':geom_d_display,
        'Hcorrected_histogram_1px':corrected_display,
        'pmeas':_prob(counts.sum(axis=1)),
        'pgeometry':pgeom,
        'pcorrected':pcorrected,
        'predicted_relative_retention_shape':shape,
        'effective_normalised_reweighting_factor':relative_implied,
        'numerical_division_guard_only':np.full(250,NUMERICAL_SHAPE_EPS),
    })
    theta_curve=pd.DataFrame({
        'orientation_mid_deg':np.arange(180,dtype=float)+.5,
        'NMS_count':counts.sum(axis=0),
        'Observed_projected_length':geometry.sum(axis=0),
        'geometric_length_factor':1./np.maximum(
            np.abs(np.cos(angles)),np.abs(np.sin(angles))),
    })
    meta=dict(pooled)
    meta['S2_measurable']=s2_count
    meta['S2_geometry_weighted']=float(length_context['S2'])
    meta['rhoM_length_px_inv']=float(np.exp(length_context['log_rhoM']))
    return {
        'Hmeas_histogram_1px':counts.sum(axis=1),
        'Hgeometry_histogram_1px':length_d1,
        'Hcorrected_histogram_1px':corrected_display,
        'Hcorrected_histogram_1px_unscaled':corrected,
        'Hcorrected_length_1px':corrected_display,
        'HG1_histogram_1px':corrected,
        'Hmeas_joint_d1_t1':counts,
        'Hmeas_joint_d5_t1':counts.reshape(50,5,180).sum(axis=1),
        'Hcount_joint_d1_t1':counts,
        'Hgeometry_joint_d1_t1':geometry,
        'Hgeometry_joint_d1_t1_display':geom_display,
        'orientation_curve_table':theta_curve,
        'curve_table':curve,
        'pooled_observables':meta,
        'pca_scores':{'PC1':float(pc1)},
        'S2_count':s2_count,
        'model_sha256':bundle['model_sha256'],
        'model_storage_format':STORAGE_FORMAT,
        'original_joblib_sha256':model.get('original_joblib_sha256'),
        'format_version':EXPECTED_FORMAT,
        'candidate_id':EXPECTED_SELECTION,
        'correction_mode':'geometry_once_then_fitted_GAM_diameter_only',
        'retention_floor':None,'ipw_floor':None,
        'numerical_division_guard':NUMERICAL_SHAPE_EPS,
        'absolute_total_length_reconstruction_supported':False,
        'predicted_relative_shape_final_1px':shape,
        'orientation_correction_applied':False,
        'corrected_joint_available':False,
    }


def save_gam_histogram_outputs(output_dir, gam_result, *, prefix='GAM'):
    """Export observed 2D COUNT/LENGTH plus ONLY corrected 1D diameter.

    No pseudo-corrected joint and no corrected orientation are created.
    """
    import json
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    count=np.asarray(gam_result['Hcount_joint_d1_t1'],float)
    geom=np.asarray(gam_result['Hgeometry_joint_d1_t1'],float)
    g1=np.asarray(gam_result['Hcorrected_histogram_1px_unscaled'],float)
    if any(arr.shape!=(250,180) for arr in (count,geom)) or g1.shape!=(250,):
        raise RuntimeError('Invalid G1-only histogram sizes')
    for arr in (count,geom,g1):
        if not np.isfinite(arr).all() or np.any(arr<0) or arr.sum()<=0:
            raise RuntimeError('Invalid nonnegative G1-only histogram')
    if np.any((geom>0)&(count<=0)) or np.any((g1>0)&(count.sum(axis=1)<=0)):
        raise RuntimeError('G1/geometry introduced unsupported histogram mass')
    d=np.arange(250,dtype=float)+.5
    t=np.arange(180,dtype=float)+.5
    p=lambda x:np.asarray(x,dtype=float)/np.asarray(x,dtype=float).sum()
    payload={
        'diameter_edges_px':np.arange(251,dtype=np.float64),
        'orientation_edges_deg':np.arange(181,dtype=np.float64),
        'model_sha256':np.asarray(gam_result['model_sha256']),
        'geometry_applied_times':np.asarray(1,dtype=np.int32),
        'is_absolute_total_length':np.asarray(False,dtype=np.bool_),
        'NMS_count_joint_native':count,
        'Geometry_length_joint_native':geom,
        'GAM_corrected_diameter_1px_native':g1,
        'NMS_count_diameter_1px_probability':p(count.sum(axis=1)),
        'Geometry_length_diameter_1px_probability':p(geom.sum(axis=1)),
        'GAM_corrected_diameter_1px_probability':p(g1),
        'Observed_length_orientation_1deg_probability':p(geom.sum(axis=0)),
    }
    np.savez_compressed(output_dir/f'{prefix}_histograms_1px_1deg.npz',**payload)
    pd.DataFrame({
        'diameter_start_px':d-.5,'diameter_end_px':d+.5,'diameter_mid_px':d,
        'NMS_count_relative_frequency':p(count.sum(axis=1)),
        'Geometry_length_relative_frequency':p(geom.sum(axis=1)),
        'GAM_corrected_diameter_relative_frequency':p(g1),
    }).to_csv(output_dir/f'{prefix}_diameter_histograms_1px.csv',
              index=False,sep=';',encoding='utf-8-sig',float_format='%.17g')
    pd.DataFrame({
        'orientation_start_deg':t-.5,'orientation_end_deg':t+.5,
        'orientation_mid_deg':t,
        'NMS_count_relative_frequency':p(count.sum(axis=0)),
        'Observed_length_relative_frequency':p(geom.sum(axis=0)),
    }).to_csv(output_dir/f'{prefix}_orientation_histograms_1deg.csv',
              index=False,sep=';',encoding='utf-8-sig',float_format='%.17g')
    stage_info=(('NMS_count',count.sum(axis=1),'raw centreline pixel count'),
                ('Geometry_length',geom.sum(axis=1),'geometric projected length'),
                ('GAM_diameter',g1,'GAM-corrected diameter'))
    pd.DataFrame([{'stage':name,'definition':desc,
                   'diameter_mass_native':float(values.sum()),
                   'nonzero_diameter_bins':int(np.count_nonzero(values)),
                   'diameter_bin_px':1}
        for name,values,desc in stage_info]).to_csv(
        output_dir/f'{prefix}_stage_diagnostics.csv',index=False,sep=';',
        encoding='utf-8-sig',float_format='%.17g')
    notes={
        'model_sha256':gam_result['model_sha256'],
        'model_format':EXPECTED_FORMAT,'model_selection':EXPECTED_SELECTION,
        'fitted_coefficients':30,
        'GAM_target_smoothing':EXPECTED_G1_TARGET_SMOOTHING,
        'GAM_penalty':EXPECTED_G1_PENALTY,
        'input':'unit-weight exported NMS, 1px diameter x 1deg axial angle',
        'pipeline':['pool counts','convert count to length once',
                    'sum over angle for measured diameter length',
                    'apply fitted GAM to diameter',
                    'orientation = sum of measured length across diameter, NO GAM'],
        'diameter_correction_only':True,
        'orientation_GAM_validation':False,
        'corrected_2D_joint_defined':False,
        'physical_total_3D_length_estimated':False,
        'no_mass_outside_observed_diameter_support':True,
    }
    (output_dir/f'{prefix}_pipeline_manifest.json').write_text(
        json.dumps(notes,indent=2,ensure_ascii=False),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5.2))
    for name,values,color in (('NMS count',count.sum(axis=1),'#777777'),
                              ('Observed length',geom.sum(axis=1),'#56B4E9'),
                              ('GAM-corrected diameter',g1,'#0072B2')):
        ax.plot(d,p(values),lw=1.7,label=name,color=color)
    ax.set_xlabel('Fibre diameter (px)')
    ax.set_ylabel('Relative frequency')
    ax.set_xlim(0,250)
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir/f'{prefix}_diameter_correction_stages.png',dpi=220)
    plt.close(fig)
    return {'n_NMS_pixels':float(count.sum()),
            'model_sha256':gam_result['model_sha256'],
            'native_input_shape':[250,180],
            'n_stages':3,'diameter_only':True}
