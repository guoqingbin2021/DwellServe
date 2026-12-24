"""Continue a confirmed output stream past its first 512 positions. Debit every extra position."""
def extend(parent):
    class Extended(parent):
        def attach_group(self):
            super().attach_group()
            self.extra_pages={}
            self.offset=0
        def schedule(self,i,log):
            if self.offset:
                log.length+=self.offset
                self.offset=0
            if log.length<512:return super().schedule(i,log)
            # A token must be committed before its predecessor's KV can be exported.
            k=self.segments[i]
            if log.length+k>3000:return
            t=max(self.now,log.stamp[-1]+(log.length+k+1)*log.step+1e-8)
            self.push(t,'stream_send',i,log)
        def on_stream_send(self,i,log):
            if not self.valid(i,log) or log.length<512:return super().on_stream_send(i,log)
            s=self.S[i]
            h=self.H[log.target]
            k=self.segments[i]
            assert not log.busy
            if log.count(self.now)<log.length+k+1:
                self.push(log.stamp[-1]+(log.length+k+1)*log.step+1e-8,'stream_send',i,log)
                return
            if s.sb_busy or s.sb_len!=s.ctx:return
            if self.mass+k>self.P['limit']*len(self.live)*self.g.cap or self.free(h,False)<k:return
            assert h.sb[i]==s.ctx+log.length and s.ctx+log.length+k<=12000
            pos=log.length
            # Use the unchanged baseline transport and both admission-credit checks on one page.
            log.length=pos%512
            try:super().on_stream_send(i,log)
            finally:log.length=pos
            if log.busy:
                self.extra_pages[i]=self.extra_pages.get(i,0)+k
                self.mass+=k;h.sb[i]+=k;self.check(h)
                if self.scoring():self.flow['extra_positions']+=k
        def on_stream_done(self,i,log):
            if not self.valid(i,log) or log.length<512:return super().on_stream_done(i,log)
            assert not self.offset
            self.offset=log.length//512*512
            log.length-=self.offset
            super().on_stream_done(i,log)
            assert self.offset==0 and log.length<log.count(self.now)
            assert self.extra_pages[i]==log.length-512
        def drop_sb(self,s):
            self.extra_pages.pop(s.id,None)
            return super().drop_sb(s)
        def session_lost(self,s,h):
            # Until promotion or eviction, the armed log remains in the receiver's ledger.
            self.extra_pages.pop(s.id,None)
            return super().session_lost(s,h)
        def on_gend(self,i,ep):
            s=self.S[i]
            if i in self.extra_pages and s.state=='gen' and ep==s.epoch and self.now>=s.gen_end-1e-8:
                h=self.H[s.sb];delta=self.extra_pages.pop(i)
                assert h.sb[i]==s.ctx+512+delta and self.books[i].length<=512+delta
                # Atomically convert or discard the acknowledged output using the original end hook.
                h.sb[i]-=delta;self.mass-=delta
            return super().on_gend(i,ep)
        def summary(self,*a):
            assert not self.extra_pages and not self.offset
            return super().summary(*a)
    return Extended
