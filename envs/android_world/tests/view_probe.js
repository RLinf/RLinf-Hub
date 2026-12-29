// Diagnostic only. Attach to the foreground app of the disposable AVD.
Java.perform(function () {
  const V = Java.use("android.view.View"), Run = Java.use("android.view.View$PerformClick");
  const pending = Java.use("java.util.IdentityHashMap").$new();
  const views = Java.use("java.util.IdentityHashMap").$new();
  const Str = Java.use("java.lang.String");
  let active = null;
  function within(ctx, fn) {
    const previous = active;
    active = ctx;
    try { return fn(); } finally { active = previous; }
  }
  V.onTouchEvent.implementation = function(e) {
    if (e.getActionMasked() !== 1) return this.onTouchEvent(e);
    const pos = Java.array("int", [0,0]);
    this.getLocationOnScreen(pos);
    const ctx = {id:"0x"+(e.getId()>>>0).toString(16),ms:Number(e.getEventTime()),
      x:e.getRawX(),y:e.getRawY(),role:this.getClass().getName().toString(),
      bounds:[pos[0],pos[1],pos[0]+this.getWidth(),pos[1]+this.getHeight()]};
    views.put(this, Str.$new(ctx.id));
    send({phase:"up",...ctx});
    return within(ctx,()=>this.onTouchEvent(e));
  };
  V.post.implementation = function(r) {
    if (!active || !Run.class.isInstance(r) || String(views.get(this)) !== active.id) return this.post(r);
    const ok = this.post(r);
    if (ok) {
      const ctx = pending.containsKey(r) ? null : active;
      pending.put(r, Str.$new(JSON.stringify(ctx)));
      send({phase:"post",ctx});
    }
    return ok;
  };
  Run.run.implementation = function() {
    const saved = pending.remove(this);
    return within(saved ? JSON.parse(saved.toString()) : null,()=>this.run());
  };
  V.performClick.implementation = function() {
    const sameView = active !== null && String(views.get(this)) === active.id;
    const result = this.performClick();
    send({phase:"performClick",ctx:active,sameView,listenerReturned:result,
      role:this.getClass().getName().toString()});
    return result;
  };
  if (globalThis.traceNavigation === true) {
    // Shadow-only. Join the exact Message on the input thread, never by delay.
    const H=Java.use('android.os.Handler'), messages=Java.use("java.util.IdentityHashMap").$new();
    let origin=null,seq=0;
    function scoped(value,fn){
      const prev=origin; origin=value;
      try{return fn();}finally{origin=prev;}
    }
    H.sendMessageAtTime.implementation=function(m,t){
      messages.remove(m);
      if(!origin || origin.tid!==Process.getCurrentThreadId())return this.sendMessageAtTime(m,t);
      const tag={id:origin.id,tid:origin.tid,msg:++seq};
      messages.put(m,Str.$new(JSON.stringify(tag)));
      const ok=this.sendMessageAtTime(m,t);
      if(!ok)messages.remove(m);
      send({phase:"enqueue",...tag,ok,stack:origin.up?Java.backtrace().frames.map(f=>f.className+"."+f.methodName):[]});
      return ok;
    };
    H.dispatchMessage.implementation=function(m){
      const saved=messages.remove(m);
      if(!saved)return this.dispatchMessage(m);
      const tag=JSON.parse(String(saved));
      if(tag.tid!==Process.getCurrentThreadId())return this.dispatchMessage(m);
      send({phase:"begin",...tag});
      try{return scoped(tag,()=>this.dispatchMessage(m));}finally{send({phase:"end",...tag});}
    };
    const A=Java.use('android.app.Activity');
    A.dispatchTouchEvent.implementation=function(e){
      const id="0x"+(e.getId()>>>0).toString(16);
      send({phase:"input",id,action:e.getActionMasked()});
      const handled=scoped({id,tid:Process.getCurrentThreadId(),up:e.getActionMasked()===1},()=>this.dispatchTouchEvent(e));
      send({phase:"handled",id,handled});
      return handled;
    };
    V.removeCallbacks.implementation=function(r){
      if(r && pending.containsKey(r)){
        const ctx=JSON.parse(String(pending.get(r)));
        const stack=Java.backtrace({limit:10}).frames.map(x=>x.className+"."+x.methodName);
        const result=this.removeCallbacks(r);
        send({phase:"remove",ctx,result,stack,origin:origin && origin.tid===Process.getCurrentThreadId()?origin:null});
        return result;
      }
      return this.removeCallbacks(r);
    };
  }
  send({phase:"ready"});
});
