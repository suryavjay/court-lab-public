(function(root){
  'use strict';
  function sigmoid(x){return x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x));}
  function features(h,a,hr,ar){return [h.elo-a.elo,h.recent_net-a.recent_net,h.season_net-a.season_net,hr-ar,Number(hr===0),Number(ar===0)];}
  function predict(x,c){return sigmoid(c.intercept+x.reduce((sum,v,i)=>sum+v*c.weights[i],0));}
  function contributions(x,c){return [{label:'Baseline / home court',value:c.intercept},...x.map((v,i)=>({label:c.labels[i],value:v*c.weights[i]}))];}
  root.CourtMath={sigmoid,features,predict,contributions};
})(typeof window==='undefined'?globalThis:window);
